import copy

import numpy as np
import pytest

from nsga3drl.data.generator import generate_instance
from nsga3drl.problem.encoding import decode, validate
from nsga3drl.rl.advantages import generalized_advantages
from nsga3drl.rl.environment import CHILD_FEATURE_NAMES, OperatorSelectionEnv
from nsga3drl.rl.rollout import concatenate_episodes, resolve_workers


def make_environment(**kwargs):
    return OperatorSelectionEnv(
        generate_instance(8, 2, seed=2, dynamic_rate=0.25),
        population_size=8, generations=2, seed=1, **kwargs,
    )


def test_children_are_pre_action_cached_and_do_not_modify_parents():
    environment = make_environment()
    observation = environment.reset()
    population = environment.algorithm.population.copy()
    objectives = environment.algorithm.objectives.copy()
    features = environment.prepare_children()
    rng_state = copy.deepcopy(environment.algorithm.rng.bit_generator.state)
    assert observation.shape == (26,)
    assert features.shape == (8, len(CHILD_FEATURE_NAMES)) == (8, 14)
    assert np.isfinite(features).all()
    features[0, 0] = -100
    assert environment.prepare_children()[0, 0] != -100
    assert environment.algorithm.rng.bit_generator.state == rng_state
    np.testing.assert_array_equal(environment.algorithm.population, population)
    np.testing.assert_array_equal(environment.algorithm.objectives, objectives)
    for child, feature in zip(environment._prepared, environment.prepare_children()):
        assert validate(child, 8, 2)
        assert all(decode(child, 2))
        expected = environment.algorithm.problem.evaluate(child) / environment.objective_scale
        np.testing.assert_allclose(feature[:2], expected, rtol=1e-6, atol=1e-6)


def test_child_features_follow_task_ids_when_coordinate_order_changes():
    instance = generate_instance(8, 2, seed=9)
    order = np.arange(8)[::-1]
    instance.task_ids = instance.task_ids[order]
    instance.task_coordinates = instance.task_coordinates[order]
    environment = OperatorSelectionEnv(instance, population_size=4, generations=1)
    environment.reset()
    features = environment.prepare_children()
    for child, feature in zip(environment._prepared, features):
        expected = environment.algorithm.problem.evaluate(child) / environment.objective_scale
        np.testing.assert_allclose(feature[:2], expected, rtol=1e-6)


def test_parent_features_match_the_selected_parents(monkeypatch):
    environment = make_environment()
    environment.reset()
    children, parents = environment.algorithm.prepare_offspring()
    monkeypatch.setattr(environment.algorithm, 'prepare_offspring', lambda: (children, parents))
    features = environment.prepare_children()
    objectives = environment.algorithm.problem.evaluate_population(children)
    np.testing.assert_allclose(features[:, 2:4],
                               (objectives - parents.mean(axis=1)) / environment.objective_scale,
                               rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(features[:, 4:6],
                               (objectives - parents.min(axis=1)) / environment.objective_scale,
                               rtol=1e-5, atol=1e-6)


def test_step_mutates_the_prepared_children_and_clears_cache(monkeypatch):
    environment = make_environment()
    environment.reset()
    environment.prepare_children()
    prepared = environment._prepared.copy()
    seen = []
    original = environment.algorithm._mutate

    def record_mutation(child, action):
        seen.append((child.copy(), action))
        return original(child, action)

    monkeypatch.setattr(environment.algorithm, '_mutate', record_mutation)
    actions = np.arange(8) % 4
    _, reward, done, info = environment.step(actions)
    np.testing.assert_array_equal(np.vstack([item[0] for item in seen]), prepared)
    np.testing.assert_array_equal([item[1] for item in seen], actions)
    assert environment._prepared is None and environment._child_features is None
    assert np.isfinite(reward) and not done
    assert sum(info['operator_counts'].values()) == 8
    assert info['events_injected'] == 0
    assert environment.algorithm.problem.task_count == 8
    assert environment.instance.events  # Input data and events are untouched.
    assert all(validate(genome, 8, 2) for genome in environment.algorithm.population)
    assert all(all(decode(genome, 2)) for genome in environment.algorithm.population)


def test_scalar_action_counts_all_children_and_finished_episode_is_guarded():
    environment = make_environment()
    environment.reset()
    _, _, _, info = environment.step(0)
    assert info['operator_counts']['swap'] == environment.population_size
    _, _, done, _ = environment.step(1)
    assert done
    with pytest.raises(RuntimeError, match='finished'):
        environment.step(0)
    with pytest.raises(RuntimeError, match='unfinished'):
        environment.prepare_children()


@pytest.mark.parametrize('action', [0.5, float('nan'), [0] * 7, [4] * 8, ['swap'] * 8,
                                  [0j] * 8, [1e100] * 8])
def test_invalid_actions_do_not_advance_environment(action):
    environment = make_environment()
    environment.reset()
    with pytest.raises(ValueError):
        environment.step(action)
    assert environment.algorithm.generation == 0


def test_fixed_geometry_normalization_is_independent_of_seed_and_preference():
    first = make_environment(reward_mode='preference', preference=(1.0, 0.0))
    second = make_environment(reward_mode='preference', preference=(0.0, 1.0))
    first.reset(seed=10)
    second.reset(seed=20)
    np.testing.assert_array_equal(first.objective_scale, second.objective_scale)
    np.testing.assert_array_equal(first.algorithm.hv_reference, second.algorithm.hv_reference)
    assert np.all(first.algorithm.objectives <= first.algorithm.hv_reference)
    assert np.all(second.algorithm.objectives <= second.algorithm.hv_reference)


@pytest.mark.parametrize('mode', ['legacy_hv', 'hv', 'preference'])
def test_reward_follows_documented_global_objective(mode):
    environment = make_environment(reward_mode=mode, preference_reward_weight=0.7)
    environment.reset()
    before_hv = environment.algorithm.current_hypervolume()
    before_cost = environment.preferred_cost()
    environment.prepare_children()
    _, reward, _, info = environment.step(np.arange(8) % 4)
    after_hv = environment.algorithm.current_hypervolume()
    denominator = max(abs(before_hv), 1e-9) if mode == 'legacy_hv' else environment.algorithm.hv_reference.prod()
    hv_reward = (after_hv - before_hv) / denominator
    expected = hv_reward + (0.7 * (before_cost - environment.preferred_cost()) if mode == 'preference' else 0)
    assert info['hv_reward'] == pytest.approx(hv_reward)
    assert reward == pytest.approx(np.clip(expected, -1, 1))
    assert environment.preferred_index() in range(8)


def test_zero_geometry_remains_finite():
    environment = make_environment(reward_mode='preference')
    environment.instance.vehicle_starts[:] = 0
    environment.instance.task_coordinates[:] = 0
    assert np.isfinite(environment.reset()).all()
    assert np.isfinite(environment.prepare_children()).all()
    _, reward, _, _ = environment.step(0)
    assert np.isfinite(reward)


def test_worker_budget_does_not_change_ppo_batch_size():
    assert resolve_workers(0, 4, cpu_count=24) == 4
    assert resolve_workers(0, 32, cpu_count=24) == 22
    assert resolve_workers(0, 32, cpu_count=1) == 1
    assert resolve_workers(1, 32, cpu_count=24) == 1
    assert resolve_workers(24, 4, cpu_count=24) == 4
    assert resolve_workers(8, 16, cpu_count=24) == 8
    with pytest.raises(ValueError):
        resolve_workers(-1, 4)
    with pytest.raises(ValueError):
        resolve_workers(0, 0)


def test_episode_concatenation_preserves_order_and_terminal_masks():
    episodes = [
        dict(rewards=np.array([1, 2]), dones=np.array([False, True])),
        dict(rewards=np.array([3]), dones=np.array([True])),
    ]
    result = concatenate_episodes(episodes)
    np.testing.assert_array_equal(result['rewards'], [1, 2, 3])
    np.testing.assert_array_equal(result['dones'], [False, True, True])
    with pytest.raises(ValueError):
        concatenate_episodes([])


def test_global_gae_isolated_at_episode_boundaries():
    advantages, returns = generalized_advantages(
        np.array([1., 2., 100.]), np.array([0.5, 0.25, 10.]),
        np.array([False, True, True]), gamma=0.9, gae_lambda=0.8,
    )
    np.testing.assert_allclose(advantages, [1.985, 1.75, 90.], rtol=1e-6)
    np.testing.assert_allclose(returns, [2.485, 2., 100.], rtol=1e-6)
    # Terminal steps must exclude the later episode's value and reward.
    changed, _ = generalized_advantages(
        np.array([1., 2., -1000.]), np.array([0.5, 0.25, -10.]),
        np.array([False, True, True]), gamma=0.9, gae_lambda=0.8,
    )
    np.testing.assert_array_equal(advantages[:2], changed[:2])
    with pytest.raises(ValueError, match='complete episode'):
        generalized_advantages(np.ones(1), np.zeros(1), np.array([False]), 0.9, 0.8)
    with pytest.raises(ValueError, match='nonzero length'):
        generalized_advantages(np.array([]), np.array([]), np.array([]), 0.9, 0.8)


@pytest.mark.parametrize('rewards,values,dones', [
    ([[1., 2.]], [[0., 0.]], [[False, True]]),
    ([float('nan')], [0.], [True]),
    ([1.], [float('inf')], [True]),
    ([1.], [0.], [2]),
    ([1., 2.], [0.], [False, True]),
])
def test_malformed_rollouts_fail_before_advantage_broadcasting(rewards, values, dones):
    with pytest.raises(ValueError):
        generalized_advantages(rewards, values, dones, 0.99, 0.95)
