from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from nsga3drl.data.io import load_dataset
from nsga3drl.dynamic.execution import execute_routes
from nsga3drl.problem.encoding import decode, encode
from nsga3drl.problem.open_mtsp import OpenMTSPProblem
from nsga3drl.rl.environment import OperatorSelectionEnv
from nsga3drl.rl.ppo import PPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved PPO operator selector on an independent dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preference", type=float, nargs=2, default=None, metavar=("EFFICIENCY", "FAIRNESS"), help="Override dataset preference for every test instance.")
    parser.add_argument("--metrics", help="JSON report path; defaults to <checkpoint>.eval.json")
    parser.add_argument("--deterministic-policy", action="store_true",
                        help="Use per-child argmax for new policies instead of fixed-seed sampling.")
    parser.add_argument(
        "--dynamic-strategy",
        choices=("tsp_scored", "greedy_score_then_tsp"),
        default="tsp_scored",
        help="Dynamic assignment policy; default preserves the existing per-vehicle TSP scoring.",
    )
    args = parser.parse_args()
    if args.generations < 1 or args.population < 4 or args.seed < 0:
        parser.error("generations must be positive, population at least 4, and seed non-negative")
    cli_preference = tuple(args.preference) if args.preference is not None else None
    if cli_preference is not None and (not np.isfinite(cli_preference).all() or
                                      min(cli_preference) < 0 or not np.isclose(sum(cli_preference), 1)):
        parser.error("preference must contain finite non-negative weights summing to 1")
    trainer = PPOTrainer.load(args.checkpoint)
    started = time.perf_counter()
    instances = load_dataset(args.dataset)
    results = []
    total_operator_counts: Counter[str] = Counter()
    total_probability_sum = np.zeros(OperatorSelectionEnv.action_count, dtype=float)
    total_probability_steps = 0
    for index, instance in enumerate(instances):
        instance_started = time.perf_counter()
        environment = OperatorSelectionEnv(
            instance,
            population_size=args.population,
            generations=args.generations,
            seed=args.seed + index,
            preference=cli_preference,
            **trainer.environment_kwargs(),
        )
        observation = environment.reset()
        action_rng = np.random.default_rng(np.random.SeedSequence([trainer.seed, environment.seed, 1]))
        done = False
        reward_sum = 0.0
        operator_counts: Counter[str] = Counter()
        probability_sum = np.zeros(OperatorSelectionEnv.action_count, dtype=float)
        while not done:
            actions, probabilities = trainer.select_actions(
                environment, observation, rng=action_rng, deterministic=args.deterministic_policy,
            )
            probability_sum += probabilities
            observation, reward, done, info = environment.step(actions)
            reward_sum += reward
            operator_counts.update(info["operator_counts"])
        total_operator_counts.update(operator_counts)
        total_probability_sum += probability_sum
        total_probability_steps += args.generations
        instance_elapsed = time.perf_counter() - instance_started
        algorithm = environment.algorithm
        preference = cli_preference if cli_preference is not None else instance.preference
        if preference is None:
            raise ValueError(f"{instance.instance_id} has no preference; supply --preference EFFICIENCY FAIRNESS")
        preferred_index = trainer.preferred_index(environment)
        preferred_genome = algorithm.population[preferred_index]
        preferred_objective = algorithm.objectives[preferred_index]
        initial_problem = OpenMTSPProblem(instance.without_events())
        initial_vehicle_route_lengths = initial_problem.route_lengths(preferred_genome).tolist()
        execution = execute_routes(
            instance,
            decode(preferred_genome, instance.vehicle_count),
            preference,
            args.dynamic_strategy,
        )
        executed_problem = OpenMTSPProblem(execution.instance)
        executed_genome = encode(execution.routes, instance.vehicle_count)
        executed_objective = executed_problem.evaluate(executed_genome)
        vehicle_route_lengths = executed_problem.route_lengths(executed_genome).tolist()
        preferred = {
            "preference": list(preference),
            "initial_total_distance": float(preferred_objective[0]),
            "initial_variance": float(preferred_objective[1]),
            "initial_vehicle_route_lengths": initial_vehicle_route_lengths,
            "total_distance": float(executed_objective[0]),
            "variance": float(executed_objective[1]),
            "vehicle_route_lengths": vehicle_route_lengths,
        }
        results.append({
            "instance_id": instance.instance_id,
            "final_hv": float(info["hypervolume"]),
            "hv_reference": algorithm.hv_reference.tolist(),
            "objective_scale": environment.objective_scale.tolist(),
            "reward_sum": float(reward_sum),
            "operator_counts": {action: operator_counts[action] for action in environment.algorithm.ACTIONS},
            "mean_operator_probabilities": {
                action: float(probability_sum[action_index] / args.generations)
                for action_index, action in enumerate(environment.algorithm.ACTIONS)
            },
            "events": len(execution.event_log),
            "active_tasks": executed_problem.task_count,
            "dynamic_time_seconds": execution.elapsed_seconds,
            "dynamic_strategy": args.dynamic_strategy,
            "dynamic_tsp_planning_seconds": sum(event["candidate_planning_seconds"] for event in execution.event_log),
            "dynamic_event_log": execution.event_log,
            "elapsed_seconds": instance_elapsed,
            "preferred_solution": preferred,
        })
        elapsed = time.perf_counter() - started
        projected_total = elapsed / (index + 1) * len(instances)
        print(
            f"instance={instance.instance_id} final_hv={info['hypervolume']:.4f} "
            f"reward_sum={reward_sum:.5f} events={len(execution.event_log)} active_tasks={executed_problem.task_count} "
            f"elapsed={instance_elapsed:.3f}s dynamic_tsp={results[-1]['dynamic_tsp_planning_seconds']:.3f}s "
            f"projected_total={projected_total:.3f}s "
            f"preferred_distance={preferred['total_distance']:.3f} preferred_variance={preferred['variance']:.3f} "
            f"initial_distance={preferred['initial_total_distance']:.3f} initial_variance={preferred['initial_variance']:.3f} "
            f"preference={preferred['preference']} "
            f"operators={dict(results[-1]['operator_counts'])} "
            f"mean_probabilities={results[-1]['mean_operator_probabilities']}"
        )
    values = np.asarray([[item["final_hv"], item["reward_sum"], item["events"], item["active_tasks"], item["elapsed_seconds"]] for item in results], dtype=float)
    total_elapsed = time.perf_counter() - started
    metrics_path = Path(args.metrics) if args.metrics else Path(args.checkpoint).with_suffix(".eval.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps({
        "mode": "evaluation",
        "checkpoint": str(args.checkpoint),
        "dataset": args.dataset,
        "policy_kind": trainer.policy_kind,
        "reward_mode": trainer.config.reward_mode,
        "action_selection": ("legacy_quota" if trainer.policy_kind == "legacy" else
                             "argmax" if args.deterministic_policy else "seeded_sampling"),
        "solution_selection": ("pareto_front_minmax" if trainer.config.reward_mode == "legacy_hv" else
                               "pareto_front_geometry_scale"),
        "instances": len(instances),
        "generations": args.generations,
        "population": args.population,
        "dynamic_strategy": args.dynamic_strategy,
        "elapsed_seconds": total_elapsed,
        "projected_total_seconds_last": (total_elapsed / len(instances) * len(instances)) if instances else 0.0,
        "mean_instance_seconds": float(values[:, 4].mean()) if len(values) else 0.0,
        "operator_counts": {action: total_operator_counts[action] for action in environment.algorithm.ACTIONS},
        "mean_operator_probabilities": {
            action: float(total_probability_sum[action_index] / max(total_probability_steps, 1))
            for action_index, action in enumerate(environment.algorithm.ACTIONS)
        },
        "results": results,
    }, indent=2), encoding="utf-8")
    print(
        f"summary instances={len(results)} mean_final_hv={values[:, 0].mean():.4f} "
        f"mean_reward_sum={values[:, 1].mean():.5f} mean_events={values[:, 2].mean():.2f} "
        f"operators={dict(total_operator_counts)} elapsed={total_elapsed:.3f}s metrics={metrics_path}"
    )


if __name__ == "__main__":
    main()
