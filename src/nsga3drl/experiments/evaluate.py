from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ..algorithms.nsga3 import NSGA3, NSGA3Result, hypervolume_2d
from ..algorithms.route_construction import initial_population
from ..data.schema import MTSPInstance
from ..dynamic.execution import execute_routes
from ..problem.encoding import decode, encode
from ..problem.open_mtsp import OpenMTSPProblem


_PPO_TRAINERS: dict[str, object] = {}


def _load_trainer(checkpoint: str):
    trainer = _PPO_TRAINERS.get(checkpoint)
    if trainer is None:
        from ..rl.ppo import PPOTrainer

        import torch

        torch.set_num_threads(1)
        trainer = PPOTrainer.load(checkpoint, device="cpu")
        _PPO_TRAINERS[checkpoint] = trainer
    return trainer


def evaluate_one(task: dict) -> dict:
    """Evaluate one method/instance/preference/strategy combination in a worker."""
    instance = MTSPInstance.load(task["instance_path"])
    preference = task["preference"]
    if preference is None:
        preference = instance.preference
    if preference is None:
        raise ValueError(f"{instance.instance_id} has no preference; pass --preference")
    preference = tuple(float(value) for value in preference)
    started = time.perf_counter()

    if task["method"] == "baseline":
        instance = instance.with_preference(preference)
        algorithm = NSGA3(
            OpenMTSPProblem(instance),
            population_size=task["population"],
            seed=task["seed"],
        )
        result = algorithm.run(task["generations"])
        operator_counts = {}
        mean_probabilities = {}
        reward_sum = 0.0
        final_hv = float(result.history[-1]["hypervolume"])
        preferred_index = result.preferred_index(preference)
        policy_metadata = dict(
            policy_kind="random_generation", reward_mode=None, action_selection="random_generation",
            solution_selection="pareto_front_minmax", hv_reference=algorithm.hv_reference.tolist(),
        )
        evolution_generations = task["generations"]
    elif task["method"] == "no_evolution":
        # Ablation: the static phase is limited to the constructive initial
        # population (4.2) and the weighted final selection (4.5); the NSGA-III
        # evolution loop is skipped entirely.  Seed, population size and
        # preference are shared with the baseline, so the initial population is
        # identical to the baseline's generation 0 and evolution is the only
        # difference between the two methods.
        instance = instance.with_preference(preference)
        problem = OpenMTSPProblem(instance)
        rng = np.random.default_rng(task["seed"])
        population = initial_population(instance, task["population"], rng)
        objectives = problem.evaluate_population(population)
        hv_reference = objectives.max(axis=0) * 1.5 + 1.0
        result = NSGA3Result(population, objectives, [])
        operator_counts = {}
        mean_probabilities = {}
        reward_sum = 0.0
        final_hv = float(hypervolume_2d(objectives, hv_reference))
        preferred_index = result.preferred_index(preference)
        policy_metadata = dict(
            policy_kind="no_evolution", reward_mode=None, action_selection="none",
            solution_selection="pareto_front_minmax", hv_reference=hv_reference.tolist(),
        )
        evolution_generations = 0
    elif task["method"] == "baseline_random_init":
        # Ablation: the full NSGA-III evolution loop runs, but the initial
        # population is purely random instead of the constructive seeds plus
        # local search.  Seed, population size, generations, preference and
        # random operator selection all match the baseline, so the initial
        # solution construction is the only difference.
        instance = instance.with_preference(preference)
        algorithm = NSGA3(
            OpenMTSPProblem(instance),
            population_size=task["population"],
            seed=task["seed"],
            initial_population_mode="random",
        )
        result = algorithm.run(task["generations"])
        operator_counts = {}
        mean_probabilities = {}
        reward_sum = 0.0
        final_hv = float(result.history[-1]["hypervolume"])
        preferred_index = result.preferred_index(preference)
        policy_metadata = dict(
            policy_kind="random_initial_population", reward_mode=None, action_selection="random_generation",
            solution_selection="pareto_front_minmax", hv_reference=algorithm.hv_reference.tolist(),
        )
        evolution_generations = task["generations"]
    else:
        from ..rl.environment import OperatorSelectionEnv

        trainer = _load_trainer(task["checkpoint"])
        environment = OperatorSelectionEnv(
            instance,
            population_size=task["population"],
            generations=task["generations"],
            seed=task["seed"],
            preference=preference,
            **trainer.environment_kwargs(),
        )
        observation = environment.reset()
        action_rng = np.random.default_rng(np.random.SeedSequence([trainer.seed, environment.seed, 1]))
        reward_sum = 0.0
        operator_counts: Counter[str] = Counter()
        probability_sum = np.zeros(OperatorSelectionEnv.action_count, dtype=float)
        done = False
        while not done:
            actions, probabilities = trainer.select_actions(environment, observation, rng=action_rng)
            probability_sum += probabilities
            observation, reward, done, info = environment.step(actions)
            reward_sum += reward
            operator_counts.update(info["operator_counts"])
        algorithm = environment.algorithm
        result = NSGA3Result(algorithm.population, algorithm.objectives, algorithm.history)
        final_hv = float(info["hypervolume"])
        preferred_index = trainer.preferred_index(environment)
        evolution_generations = task["generations"]
        policy_metadata = dict(
            policy_kind=trainer.policy_kind, reward_mode=trainer.config.reward_mode,
            action_selection="legacy_quota" if trainer.policy_kind == "legacy" else "seeded_sampling",
            solution_selection=("pareto_front_minmax" if trainer.config.reward_mode == "legacy_hv" else
                                "pareto_front_geometry_scale"),
            hv_reference=algorithm.hv_reference.tolist(), objective_scale=environment.objective_scale.tolist(),
        )
        operator_counts = {
            name: int(operator_counts[name]) for name in algorithm.ACTIONS
        }
        mean_probabilities = {
            name: float(probability_sum[index] / task["generations"])
            for index, name in enumerate(algorithm.ACTIONS)
        }

    preferred_genome = result.population[preferred_index]
    initial_objective = result.objectives[preferred_index]
    initial_problem = OpenMTSPProblem(instance.without_events())
    initial_lengths = initial_problem.route_lengths(preferred_genome).tolist()
    execution = execute_routes(
        instance,
        decode(preferred_genome, instance.vehicle_count),
        preference,
        task["dynamic_strategy"],
    )
    executed_problem = OpenMTSPProblem(execution.instance)
    executed_genome = encode(execution.routes, instance.vehicle_count)
    final_objective = executed_problem.evaluate(executed_genome)
    total_elapsed = time.perf_counter() - started

    row = {
        "instance_id": instance.instance_id,
        "final_hv": final_hv,
        "evolution_generations": evolution_generations,
        **policy_metadata,
        "reward_sum": float(reward_sum),
        "operator_counts": operator_counts,
        "mean_operator_probabilities": mean_probabilities,
        "events": len(execution.event_log),
        "active_tasks": executed_problem.task_count,
        "dynamic_time_seconds": execution.elapsed_seconds,
        "dynamic_strategy": task["dynamic_strategy"],
        "dynamic_tsp_planning_seconds": sum(
            event["candidate_planning_seconds"] for event in execution.event_log
        ),
        "dynamic_event_log": execution.event_log,
        "elapsed_seconds": total_elapsed,
        "preferred_solution": {
            "preference": list(preference),
            "initial_total_distance": float(initial_objective[0]),
            "initial_variance": float(initial_objective[1]),
            "initial_vehicle_route_lengths": initial_lengths,
            "total_distance": float(final_objective[0]),
            "variance": float(final_objective[1]),
            "vehicle_route_lengths": executed_problem.route_lengths(executed_genome).tolist(),
        },
    }
    return row


def preference_label(preference: tuple[float, float] | list[float] | None) -> str:
    if preference is None:
        return "dataset_preference"
    efficiency, fairness = preference
    return f"e{round(efficiency * 100):03d}_f{round(fairness * 100):03d}"


def summarize_case(
    rows: list[dict],
    method: str,
    model_version: str | None,
    strategy: str,
    preference: list[float] | None,
    dataset: str,
    generations: int,
    population: int,
    checkpoint: str | None,
) -> dict:
    """Build a result document compatible with existing evaluation JSON files."""
    operator_counts: Counter[str] = Counter()
    probability_sums: Counter[str] = Counter()
    for row in rows:
        operator_counts.update(row["operator_counts"])
        probability_sums.update(row["mean_operator_probabilities"])
    mean_probabilities = {
        name: probability_sums[name] / max(len(rows), 1)
        for name in probability_sums
    }
    report = {
        "mode": "evaluation" if method == "ppo" else method,
        "method": method,
        "model_version": model_version,
        "dataset": dataset,
        "instances": len(rows),
        "generations": generations,
        "population": population,
        "dynamic_strategy": strategy,
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
        "task_elapsed_seconds_sum": sum(row["elapsed_seconds"] for row in rows),
        "mean_instance_seconds": (
            sum(row["elapsed_seconds"] for row in rows) / len(rows) if rows else 0.0
        ),
        "operator_counts": dict(operator_counts),
        "mean_operator_probabilities": mean_probabilities,
        "results": rows,
    }
    if rows:
        report["evolution_generations"] = rows[0].get("evolution_generations", generations)
    if method == "no_evolution":
        report["description"] = (
            "ablation: static phase limited to the constructive initial population and the "
            "weighted final Pareto selection; no NSGA-III evolution is performed"
        )
    if checkpoint is not None:
        report["checkpoint"] = checkpoint
    for name in ("policy_kind", "reward_mode", "action_selection", "solution_selection"):
        if rows and name in rows[0] and all(row.get(name) == rows[0][name] for row in rows):
            report[name] = rows[0][name]
    if preference is not None:
        report["preference_override"] = preference
    return report
