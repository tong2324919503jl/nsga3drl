from dataclasses import asdict

import numpy as np
import pytest

torch = pytest.importorskip('torch', reason='PPO tests require existing PyTorch; no dependencies are installed by tests')

from nsga3drl.data.generator import generate_instance
from nsga3drl.experiments.evaluate import evaluate_one
from nsga3drl.rl.environment import OperatorSelectionEnv
from nsga3drl.rl.ppo import ChildActorCritic, PPOConfig, PPOTrainer, generalized_advantages


@pytest.fixture(autouse=True)
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_trainer(**kwargs):
    return PPOTrainer(26, 4, seed=4, hidden_size=32, **kwargs)


def make_environments():
    return [OperatorSelectionEnv(generate_instance(8, 2, seed=seed),
                                 population_size=8, generations=3, seed=seed)
            for seed in (4, 5)]


def test_child_model_is_equivariant_and_critic_is_invariant():
    torch.manual_seed(7)
    model = ChildActorCritic(26, 14, 4, hidden_size=32)
    observations = torch.randn(2, 26)
    children = torch.randn(2, 8, 14)
    permutation = torch.tensor([3, 6, 1, 5, 0, 7, 2, 4])
    distribution, values = model(observations, children)
    permuted, permuted_values = model(observations, children[:, permutation])
    assert distribution.probs.shape == (2, 8, 4)
    assert values.shape == (2,)
    assert not torch.allclose(distribution.probs[:, 0], distribution.probs[:, 1])
    torch.testing.assert_close(permuted.probs, distribution.probs[:, permutation])
    torch.testing.assert_close(permuted_values, values)


def test_gae_stops_at_episode_boundaries():
    advantages, returns = generalized_advantages(
        np.array([1., 2., 100.]), np.array([0.5, 0.25, 10.]),
        np.array([False, True, True]), gamma=0.9, gae_lambda=0.8,
    )
    np.testing.assert_allclose(advantages, [1.985, 1.75, 90.], rtol=1e-6)
    np.testing.assert_allclose(returns, [2.485, 2., 100.], rtol=1e-6)
    with pytest.raises(ValueError, match='complete episode'):
        generalized_advantages(np.ones(1), np.zeros(1), np.array([False]), 0.9, 0.8)


def test_child_update_and_checkpoint_roundtrip(tmp_path):
    trainer = make_trainer()
    environments = make_environments()
    rollout = trainer.collect(environments)
    assert rollout['children'].shape == (6, 8, 14)
    assert rollout['actions'].shape == rollout['log_probs'].shape == (6, 8)
    np.testing.assert_array_equal(rollout['dones'], [False, False, True, False, False, True])
    metrics = trainer.update(rollout)
    assert all(np.isfinite(value) for value in metrics.values())
    checkpoint = tmp_path / 'ppo.pt'
    trainer.save(checkpoint)
    loaded = PPOTrainer.load(checkpoint)
    assert loaded.policy_kind == 'child'
    assert asdict(loaded.config) == asdict(trainer.config)
    assert loaded.optimizer.state_dict()['state']
    observation = environments[0].reset()
    children = environments[0].prepare_children()
    np.testing.assert_array_equal(loaded.operator_probabilities(observation, children),
                                  trainer.operator_probabilities(observation, children))
    assert not checkpoint.with_name('ppo.pt.tmp').exists()


def test_each_child_can_choose_its_own_operator_without_fixed_quotas(monkeypatch):
    trainer = make_trainer()
    environment = make_environments()[0]
    observation = environment.reset()
    probabilities = np.zeros((8, 4), dtype=np.float32)
    desired = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    probabilities[np.arange(8), desired] = 1
    monkeypatch.setattr(trainer, 'operator_probabilities', lambda obs, children: probabilities)
    actions, means = trainer.select_actions(environment, observation, deterministic=True)
    np.testing.assert_array_equal(actions, desired)
    np.testing.assert_allclose(means, [3/8, 2/8, 3/8, 0])
    _, _, _, info = environment.step(actions)
    assert info['operator_counts']['separator_shift'] == 0


def test_zero_rng_draw_cannot_select_a_zero_probability_operator():
    trainer = make_trainer(policy_kind='population')
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.zero_()
        trainer.model.policy.bias.copy_(torch.tensor([-1000., 0., -1000., -1000.]))

    class BoundaryRng:
        def random(self, count):
            return np.zeros(count)

    actions, logs, value = trainer.act_population(np.zeros(26), 8, rng=BoundaryRng())
    np.testing.assert_array_equal(actions, np.ones(8, dtype=int))
    assert np.isfinite(logs).all() and np.isfinite(value)


def test_actor_uses_global_advantages_instead_of_operator_credit():
    config = PPOConfig(epochs=1, entropy_coefficient=0, value_coefficient=0, target_kl=0)
    first = make_trainer(config=config)
    second = make_trainer(config=PPOConfig(**asdict(config)))
    rollout = first.collect(make_environments())
    changed_credits = {key: value.copy() for key, value in rollout.items()}
    changed_credits['operator_credits'][:] = 999
    before = {name: value.clone() for name, value in first.model.state_dict().items()}
    first.update(rollout)
    second.update(changed_credits)
    for name, value in first.model.state_dict().items():
        torch.testing.assert_close(value, second.model.state_dict()[name], rtol=0, atol=0)
    assert any(not torch.equal(before[name], value) for name, value in first.model.state_dict().items()
               if name.startswith('actor.'))
    # Changing only global reward must change the actor update.
    third = make_trainer(config=PPOConfig(**asdict(config)))
    inverse_rewards = {key: value.copy() for key, value in rollout.items()}
    inverse_rewards['values'][:] = 0
    inverse_rewards['rewards'][:] = np.arange(len(rollout['rewards'])) + 1
    fourth = make_trainer(config=PPOConfig(**asdict(config)))
    third.update(inverse_rewards)
    inverse_rewards['rewards'] *= -1
    fourth.update(inverse_rewards)
    assert any(not torch.equal(value, fourth.model.state_dict()[name])
               for name, value in third.model.state_dict().items() if name.startswith('actor.'))


def test_ppo_clips_the_joint_action_ratio():
    trainer = make_trainer(config=PPOConfig(epochs=1, learning_rate=1e-5, target_kl=0))
    rollout = trainer.collect(make_environments())
    rollout['log_probs'] = rollout['log_probs'] - np.log(1.3) / 8
    metrics = trainer.update(rollout)
    # Each child's ratio is only 1.033, but the joint ratio is 1.3.
    assert metrics['clip_fraction'] == pytest.approx(1)
    assert metrics['approximate_kl'] == pytest.approx(0.3 - np.log(1.3), abs=2e-5)


def test_kl_guard_rejects_a_stale_rollout():
    trainer = make_trainer()
    rollout = trainer.collect(make_environments())
    rollout['log_probs'] -= 1
    with pytest.raises(ValueError, match='policy differs'):
        trainer.update(rollout)


def test_population_ablation_works_without_child_features():
    trainer = make_trainer(policy_kind='population')
    rollout = trainer.collect(make_environments())
    assert rollout['children'].shape == (6, 8, 0)
    assert np.isfinite(trainer.update(rollout)['loss'])


def test_original_checkpoint_loads_and_keeps_historical_quota_rule(tmp_path):
    original = make_trainer(policy_kind='legacy', config=PPOConfig(reward_mode='legacy_hv'))
    old_fields = ('learning_rate', 'gamma', 'gae_lambda', 'clip_ratio', 'epochs',
                  'entropy_coefficient', 'value_coefficient')
    path = tmp_path / 'legacy.pt'
    torch.save(dict(
        model_state=original.model.state_dict(), optimizer_state=original.optimizer.state_dict(),
        config={name: getattr(original.config, name) for name in old_fields},
        observation_size=26, action_count=4, seed=4,
    ), path)
    loaded = PPOTrainer.load(path)
    environment = make_environments()[0]
    observation = environment.reset()
    assert loaded.hidden_size == 32 and loaded.policy_kind == 'legacy'
    assert loaded.config.reward_mode == 'legacy_hv'
    probabilities = original.operator_probabilities(observation)
    np.testing.assert_array_equal(loaded.operator_probabilities(observation), probabilities)
    raw = probabilities * 4
    counts = np.floor(raw).astype(int) + 1
    counts[np.argsort(-(raw - np.floor(raw)), kind='stable')[:8 - counts.sum()]] += 1
    actions, _ = loaded.select_actions(environment, observation)
    np.testing.assert_array_equal(actions, np.repeat(np.arange(4), counts))
    assert loaded.greedy_action(observation) in range(4)
    loaded.save(tmp_path / 'resaved.pt')
    assert PPOTrainer.load(tmp_path / 'resaved.pt').policy_kind == 'legacy'


def test_checkpoint_rejects_mismatched_child_schema(tmp_path):
    trainer = make_trainer()
    path = tmp_path / 'child.pt'
    trainer.save(path)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['child_feature_names'] = ('wrong_layout',)
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='schema'):
        PPOTrainer.load(path)


def test_child_checkpoint_integrates_with_batch_evaluation(tmp_path):
    trainer = make_trainer()
    checkpoint = tmp_path / 'child.pt'
    trainer.save(checkpoint)
    instance = generate_instance(8, 2, seed=2)
    instance_path = tmp_path / 'instance.json'
    instance.save(instance_path)
    task = dict(instance_path=str(instance_path), method='ppo', checkpoint=str(checkpoint),
                preference=[1., 0.], population=8, generations=2, seed=5, dynamic_strategy='tsp_scored')
    first = evaluate_one(task)
    second = evaluate_one(task)
    assert first['policy_kind'] == 'child'
    assert first['action_selection'] == 'seeded_sampling'
    assert first['solution_selection'] == 'pareto_front_geometry_scale'
    assert first['preferred_solution'] == second['preferred_solution']
    assert sum(first['operator_counts'].values()) == 16
    assert first['operator_counts'] == second['operator_counts']


@pytest.mark.parametrize('options', [dict(epochs=0), dict(gamma=2), dict(gae_lambda=-1),
                                     dict(learning_rate=0), dict(target_kl=float('nan')),
                                     dict(reward_mode='unknown')])
def test_invalid_ppo_configuration_fails_early(options):
    with pytest.raises(ValueError):
        PPOConfig(**options)
