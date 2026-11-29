import argparse
from pathlib import Path

import numpy as np
import pytest

from nsga3drl.algorithms.nsga3 import NSGA3
from nsga3drl.algorithms.route_construction import random_population
from nsga3drl.data.generator import generate_instance
from nsga3drl.experiments.batch import _build_tasks
from nsga3drl.experiments.evaluate import evaluate_one
from nsga3drl.problem.encoding import decode, validate
from nsga3drl.problem.open_mtsp import OpenMTSPProblem


def test_random_population_is_legal_and_deterministic() -> None:
    instance = generate_instance(40, 4, seed=7, dynamic_rate=0.1)
    first = random_population(instance, 16, np.random.default_rng(21))
    second = random_population(instance, 16, np.random.default_rng(21))
    np.testing.assert_array_equal(first, second)
    assert all(validate(genome, 40, 4) for genome in first)
    assert all(all(route for route in decode(genome, 4)) for genome in first)


def test_random_init_mode_changes_initial_population() -> None:
    instance = generate_instance(40, 4, seed=7, dynamic_rate=0.1)
    constructive = NSGA3(OpenMTSPProblem(instance), population_size=16, seed=21)
    constructive.initialize()
    random = NSGA3(
        OpenMTSPProblem(instance), population_size=16, seed=21, initial_population_mode="random"
    )
    random.initialize()
    assert not np.array_equal(constructive.population, random.population)
    assert all(validate(genome, 40, 4) for genome in random.population)
    assert all(all(route for route in decode(genome, 4)) for genome in random.population)


def test_random_init_mode_rejects_unknown_value() -> None:
    instance = generate_instance(12, 3, seed=5)
    with pytest.raises(ValueError):
        NSGA3(OpenMTSPProblem(instance), population_size=8, seed=1, initial_population_mode="bogus")


def test_evaluate_one_baseline_random_init_row_schema(tmp_path: Path) -> None:
    instance = generate_instance(40, 4, seed=5, dynamic_rate=0.1)
    path = tmp_path / "instance.json"
    instance.save(path)
    preference = (0.7, 0.3)
    row = evaluate_one({
        "instance_path": str(path),
        "instance_id": instance.instance_id,
        "method": "baseline_random_init",
        "model_version": None,
        "dynamic_strategy": "tsp_scored",
        "preference": list(preference),
        "checkpoint": None,
        "generations": 5,
        "population": 16,
        "seed": 42,
    })
    assert row["policy_kind"] == "random_initial_population"
    assert row["evolution_generations"] == 5
    assert row["events"] == 4
    assert row["active_tasks"] == 44
    preferred = row["preferred_solution"]
    assert preferred["preference"] == list(preference)
    assert preferred["initial_total_distance"] > 0.0
    assert preferred["total_distance"] > 0.0
    assert len(preferred["vehicle_route_lengths"]) == 4
    assert row["operator_counts"] == {}
    assert row["final_hv"] >= 0.0


def test_build_tasks_allows_baseline_random_init_without_checkpoint(tmp_path: Path) -> None:
    instance = generate_instance(30, 3, seed=13, dynamic_rate=0.1)
    path = tmp_path / "instance.json"
    instance.save(path)
    args = argparse.Namespace(
        method=["baseline", "baseline_random_init"],
        dynamic_strategy=["tsp_scored"],
        population=32,
        generations=240,
        seed=42,
    )
    tasks = _build_tasks(args, [path], [instance], [[1.0, 0.0]], [])
    methods = {task["method"] for task in tasks}
    assert methods == {"baseline", "baseline_random_init"}
    assert all(task["checkpoint"] is None for task in tasks)
    assert len(tasks) == 2
