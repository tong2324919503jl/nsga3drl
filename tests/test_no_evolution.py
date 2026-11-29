import argparse
from pathlib import Path

import numpy as np

from nsga3drl.algorithms.nsga3 import NSGA3, NSGA3Result, non_dominated_sort
from nsga3drl.algorithms.route_construction import initial_population
from nsga3drl.data.generator import generate_instance
from nsga3drl.experiments.batch import _build_tasks
from nsga3drl.experiments.evaluate import evaluate_one, summarize_case
from nsga3drl.problem.open_mtsp import OpenMTSPProblem


def test_no_evolution_shares_baseline_initial_population() -> None:
    """The ablation must start from exactly the baseline's generation-0 population."""
    instance = generate_instance(40, 4, seed=7, dynamic_rate=0.1)
    preference = (0.6, 0.4)
    prepared = instance.with_preference(preference)
    seed = 21

    algorithm = NSGA3(OpenMTSPProblem(prepared), population_size=16, seed=seed)
    algorithm.initialize()

    rng = np.random.default_rng(seed)
    population = initial_population(prepared, 16, rng)
    np.testing.assert_array_equal(algorithm.population, population)
    assert np.array_equal(algorithm.objectives, OpenMTSPProblem(prepared).evaluate_population(population))


def test_no_evolution_selects_extreme_objectives_at_extreme_weights() -> None:
    """Pure efficiency weight must pick the front's minimum f1; pure fairness its minimum f2."""
    instance = generate_instance(40, 4, seed=11, dynamic_rate=0.1)
    population = initial_population(instance, 24, np.random.default_rng(3))
    problem = OpenMTSPProblem(instance)
    objectives = problem.evaluate_population(population)
    front = objectives[non_dominated_sort(objectives)[0]]
    result = NSGA3Result(population, objectives, [])

    efficiency_choice = result.preferred_index((1.0, 0.0))
    fairness_choice = result.preferred_index((0.0, 1.0))
    assert np.isclose(objectives[efficiency_choice][0], front[:, 0].min())
    assert np.isclose(objectives[fairness_choice][1], front[:, 1].min())


def test_evaluate_one_no_evolution_row_schema(tmp_path: Path) -> None:
    instance = generate_instance(60, 4, seed=5, dynamic_rate=0.1)
    path = tmp_path / "instance.json"
    instance.save(path)
    preference = (0.7, 0.3)
    row = evaluate_one({
        "instance_path": str(path),
        "instance_id": instance.instance_id,
        "method": "no_evolution",
        "model_version": None,
        "dynamic_strategy": "tsp_scored",
        "preference": list(preference),
        "checkpoint": None,
        "generations": 240,
        "population": 32,
        "seed": 42,
    })
    assert row["policy_kind"] == "no_evolution"
    assert row["evolution_generations"] == 0
    assert row["events"] == 6
    assert row["active_tasks"] == 66
    assert row["dynamic_strategy"] == "tsp_scored"
    preferred = row["preferred_solution"]
    assert preferred["preference"] == list(preference)
    assert preferred["initial_total_distance"] > 0.0
    assert preferred["total_distance"] > 0.0
    assert len(preferred["vehicle_route_lengths"]) == 4
    assert row["operator_counts"] == {}
    assert row["final_hv"] >= 0.0


def test_summarize_case_no_evolution_report(tmp_path: Path) -> None:
    instance = generate_instance(40, 3, seed=9, dynamic_rate=0.1)
    path = tmp_path / "instance.json"
    instance.save(path)
    row = evaluate_one({
        "instance_path": str(path),
        "instance_id": instance.instance_id,
        "method": "no_evolution",
        "model_version": None,
        "dynamic_strategy": "greedy_score_then_tsp",
        "preference": [0.5, 0.5],
        "checkpoint": None,
        "generations": 240,
        "population": 32,
        "seed": 42,
    })
    report = summarize_case(
        [row], "no_evolution", None, "greedy_score_then_tsp", [0.5, 0.5],
        "dataset", 240, 32, None,
    )
    assert report["mode"] == "no_evolution"
    assert report["method"] == "no_evolution"
    assert report["evolution_generations"] == 0
    assert "no NSGA-III evolution" in report["description"]
    assert report["instances"] == 1


def test_build_tasks_allows_no_evolution_without_checkpoint(tmp_path: Path) -> None:
    """The ablation method must not require a PPO checkpoint in the batch task grid."""
    instance = generate_instance(30, 3, seed=13, dynamic_rate=0.1)
    path = tmp_path / "instance.json"
    instance.save(path)
    args = argparse.Namespace(
        method=["baseline", "no_evolution"],
        dynamic_strategy=["tsp_scored"],
        population=32,
        generations=240,
        seed=42,
    )
    tasks = _build_tasks(args, [path], [instance], [[1.0, 0.0]], [])
    methods = {task["method"] for task in tasks}
    assert methods == {"baseline", "no_evolution"}
    assert all(task["checkpoint"] is None for task in tasks)
    assert len(tasks) == 2
