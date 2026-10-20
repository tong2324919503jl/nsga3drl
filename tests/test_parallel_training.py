import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch', reason='Parallel PPO tests require existing PyTorch')

from nsga3drl.data.generator import generate_instance
from nsga3drl.rl.environment import OperatorSelectionEnv
from nsga3drl.rl.ppo import PPOConfig, PPOTrainer
from nsga3drl.rl.rollout import RolloutCollector


def environments():
    # Deliberately unequal episode durations to exercise completion ordering.
    return [OperatorSelectionEnv(generate_instance(8, 2, seed=seed, preference=(1., 0.)),
                                 population_size=8, generations=generations, seed=seed)
            for seed, generations in ((10, 2), (11, 3), (12, 1))]


def test_parallel_rollouts_match_serial_and_pool_updates_frozen_weights():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        serial = PPOTrainer(26, 4, hidden_size=32, seed=5, config=PPOConfig(epochs=1))
        parallel = PPOTrainer(26, 4, hidden_size=32, seed=5, config=PPOConfig(epochs=1))
        prior_environment = {name: os.environ.get(name) for name in
                             ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}
        before = {name: value.clone() for name, value in parallel.model.state_dict().items()}
        with RolloutCollector(1) as serial_collector, RolloutCollector(2) as parallel_collector:
            pool = parallel_collector.pool
            for _ in range(2):
                serial_envs, parallel_envs = environments(), environments()
                first = serial_collector.collect(serial, serial_envs)
                second = parallel_collector.collect(parallel, parallel_envs)
                assert parallel_collector.pool is pool
                assert parallel_collector.last_metrics['active_workers'] == 2
                assert [env.seed for env in parallel_envs] == [10, 11, 12]
                for name in first:
                    np.testing.assert_allclose(first[name], second[name], rtol=1e-6, atol=1e-7, err_msg=name)
                np.testing.assert_array_equal(second['dones'], [False, True, False, False, True, True])
                for name, value in parallel.model.state_dict().items():
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)
                serial.update(first)
                parallel.update(second)
                for name, value in serial.model.state_dict().items():
                    torch.testing.assert_close(value, parallel.model.state_dict()[name], rtol=1e-6, atol=1e-7)
                before = {name: value.clone() for name, value in parallel.model.state_dict().items()}
        assert parallel_collector.pool is None
        assert {name: os.environ.get(name) for name in prior_environment} == prior_environment
    finally:
        torch.set_num_threads(previous_threads)


def test_training_cli_uses_existing_data_read_only_and_writes_reports(tmp_path):
    dataset = tmp_path / 'existing_dataset'
    dataset.mkdir()
    instance = generate_instance(8, 2, seed=19, preference=(0., 1.))
    instance.save(dataset / 'instance.json')
    before = {path.name: path.read_bytes() for path in dataset.iterdir()}
    checkpoint = tmp_path / 'child.pt'
    project = Path(__file__).resolve().parents[1]
    process_environment = os.environ.copy()
    process_environment['PYTHONPATH'] = str(project / 'src') + os.pathsep + process_environment.get('PYTHONPATH', '')
    result = subprocess.run([
        sys.executable, str(project / 'scripts/train_ppo.py'), '--dataset', str(dataset),
        '--validation-dataset', str(dataset), '--validation-every', '1',
        '--checkpoint', str(checkpoint), '--updates', '2', '--episodes-per-update', '2',
        '--workers', '2', '--population', '4', '--generations', '2', '--hidden-size', '16', '--seed', '7',
    ], cwd=project, env=process_environment, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert checkpoint.exists() and checkpoint.with_name('child.best.pt').exists()
    report = json.loads(checkpoint.with_suffix('.train.json').read_text())
    assert report['updates_completed'] == 2
    assert report['workers'] == report['episodes_per_update'] == 2
    assert report['policy_kind'] == 'child'
    assert report['reward_mode'] == 'preference'
    assert report['updates'][0]['validation']['instances'] == 1
    assert report['updates'][0]['collection_seconds'] > 0
    assert report['updates'][1]['optimization_seconds'] > 0
    assert {path.name: path.read_bytes() for path in dataset.iterdir()} == before
    # Standalone evaluation must also handle the new child checkpoint.
    evaluation = subprocess.run([
        sys.executable, str(project / 'scripts/evaluate_ppo.py'), '--dataset', str(dataset),
        '--checkpoint', str(checkpoint), '--population', '4', '--generations', '2',
    ], cwd=project, env=process_environment, capture_output=True, text=True, timeout=60)
    assert evaluation.returncode == 0, evaluation.stdout + evaluation.stderr
    report = json.loads(checkpoint.with_suffix('.eval.json').read_text())
    assert report['policy_kind'] == 'child' and report['instances'] == 1
    assert {path.name: path.read_bytes() for path in dataset.iterdir()} == before
