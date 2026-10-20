import numpy as np

from nsga3drl.algorithms.nsga3 import NSGA3, non_dominated_sort
from nsga3drl.algorithms.route_construction import ensure_nonempty_routes
from nsga3drl.data.generator import generate_instance
from nsga3drl.problem.encoding import decode, encode, validate
from nsga3drl.problem.open_mtsp import OpenMTSPProblem


def test_nsga3_preserves_legal_population() -> None:
    instance = generate_instance(12, 3, seed=5)
    result = NSGA3(OpenMTSPProblem(instance), population_size=12, seed=5).run(3)
    assert all(validate(genome, 12, 3) for genome in result.population)
    assert all(all(route for route in decode(genome, 3)) for genome in result.population)
    assert result.history[-1]["hypervolume"] >= 0
    assert result.preferred_index((0.5, 0.5)) in result.pareto_indices


def test_unprepared_baseline_preserves_original_rng_order():
    instance = generate_instance(8, 2, seed=12)
    current = NSGA3(OpenMTSPProblem(instance), population_size=8, seed=9)
    reference = NSGA3(OpenMTSPProblem(instance), population_size=8, seed=9)
    current.initialize()
    reference.initialize()
    # Directly reproduce the original baseline's per-generation action draw
    # followed by alternating parent/crossover/mutation RNG operations.
    action = int(reference.rng.integers(4))
    ranks = np.empty(8, dtype=int)
    for rank, front in enumerate(non_dominated_sort(reference.objectives)):
        ranks[front] = rank

    def original_tournament():
        candidates = reference.rng.choice(8, size=2, replace=False)
        winner = min(candidates, key=lambda item: ranks[int(item)])
        return reference.population[winner]

    expected = []
    for _ in range(8):
        child = reference._ox(original_tournament(), original_tournament())
        child = reference._mutate(child, action)
        expected.append(encode(ensure_nonempty_routes(decode(child, 2)), 2))
    np.testing.assert_array_equal(current._offspring(), np.vstack(expected))
    assert current.rng.bit_generator.state == reference.rng.bit_generator.state
