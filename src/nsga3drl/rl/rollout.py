"""Synchronous, on-policy CPU rollout collection with persistent workers.

Workers never optimize or write checkpoints. Parallelism changes scheduling,
not episode seeds, batch size, episode ordering, or PPO update frequency.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing as mp
import os
import time
from typing import TYPE_CHECKING

import numpy as np

from .environment import OperatorSelectionEnv

if TYPE_CHECKING:
    from .ppo import PPOTrainer


_THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_WORKER_TRAINER = None
_WORKER_VERSION = None


def resolve_workers(requested: int, episodes_per_update: int, cpu_count: int | None = None) -> int:
    if requested < 0 or episodes_per_update < 1:
        raise ValueError("workers must be non-negative and episodes_per_update positive")
    available = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    automatic = max(1, available - 2)
    return min(requested or automatic, episodes_per_update)


def collect_episode(trainer: PPOTrainer, environment: OperatorSelectionEnv) -> dict[str, np.ndarray]:
    # One episode-local RNG stream, regardless of its worker or completion order.
    rng = np.random.default_rng(np.random.SeedSequence([trainer.seed, environment.seed, 1]))
    for name, value in trainer.environment_kwargs().items():
        setattr(environment, name, value)
    observation = environment.reset(seed=environment.seed)
    names = ("observations", "actions", "log_probs", "rewards", "values", "dones",
             "operator_credits", "children", "hv_rewards", "preference_gains")
    data = {name: [] for name in names}
    done = False
    trainer.model.eval()
    while not done:
        children = (environment.prepare_children() if trainer.policy_kind == "child" else
                    np.empty((environment.population_size, 0), dtype=np.float32))
        actions, logs, value = trainer.act_population(
            observation, environment.population_size,
            children if trainer.policy_kind == "child" else None, rng,
        )
        following, reward, done, info = environment.step(actions)
        step = dict(
            observations=observation, actions=actions, log_probs=logs, rewards=reward,
            values=value, dones=done, children=children,
            operator_credits=[info["operator_credits"][name] for name in environment.algorithm.ACTIONS],
            hv_rewards=info["hv_reward"], preference_gains=info["preference_gain"],
        )
        for name in names:
            data[name].append(step[name])
        observation = following
    return {name: np.asarray(values) for name, values in data.items()}


def concatenate_episodes(episodes: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not episodes:
        raise ValueError("at least one episode is required")
    # Do not interleave time steps: terminal masks in GAE isolate episodes.
    return {name: np.concatenate([episode[name] for episode in episodes], axis=0)
            for name in episodes[0]}


def _worker_initialize() -> None:
    for variable in _THREAD_VARIABLES:
        os.environ[variable] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _worker_episode(payload: tuple) -> dict[str, np.ndarray]:
    global _WORKER_TRAINER, _WORKER_VERSION
    from .ppo import PPOConfig, PPOTrainer
    import torch

    snapshot, specification = payload
    if _WORKER_TRAINER is None or _WORKER_TRAINER.model_spec() != snapshot["spec"]:
        _WORKER_TRAINER = PPOTrainer(
            **snapshot["spec"], config=PPOConfig(**snapshot["config"]), seed=snapshot["seed"],
        )
        _WORKER_VERSION = None
    if _WORKER_VERSION != snapshot["version"]:
        _WORKER_TRAINER.model.load_state_dict(
            {name: torch.from_numpy(value) for name, value in snapshot["weights"].items()}
        )
        _WORKER_TRAINER.config = PPOConfig(**snapshot["config"])
        _WORKER_TRAINER.seed = snapshot["seed"]
        _WORKER_VERSION = snapshot["version"]
    return collect_episode(_WORKER_TRAINER, OperatorSelectionEnv(**specification))


class RolloutCollector:
    """Keep a spawn-based pool alive across all PPO updates."""

    def __init__(self, workers: int = 1):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.workers = workers
        self.pool: ProcessPoolExecutor | None = None
        self.iteration = 0
        self.last_metrics: dict[str, float] = {}
        self._saved_environment: dict[str, str | None] = {}

    def __enter__(self) -> RolloutCollector:
        if self.workers > 1:
            # Set before spawn imports NumPy/PyTorch, not only in initializer.
            self._saved_environment = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
            for name in _THREAD_VARIABLES:
                os.environ[name] = "1"
            self.pool = ProcessPoolExecutor(
                max_workers=self.workers, mp_context=mp.get_context("spawn"),
                initializer=_worker_initialize,
            )
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)
                self.pool = None
        finally:
            for name, value in self._saved_environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            self._saved_environment.clear()

    def collect(self, trainer: PPOTrainer, environments: list[OperatorSelectionEnv]) -> dict[str, np.ndarray]:
        if not environments:
            raise ValueError("at least one environment is required")
        started = time.perf_counter()
        if self.workers == 1:
            result = trainer.collect(environments)
        else:
            if self.pool is None:
                raise RuntimeError("use RolloutCollector as a context manager")
            self.iteration += 1
            # CPU NumPy copies avoid torch shared-memory reducers and GPU IPC.
            snapshot = dict(
                spec=trainer.model_spec(), config=asdict(trainer.config), seed=trainer.seed,
                version=(os.getpid(), id(self), self.iteration),
                weights={name: value.detach().cpu().numpy().copy()
                         for name, value in trainer.model.state_dict().items()},
            )
            specifications = [dict(
                instance=env.instance, population_size=env.population_size,
                generations=env.generations, seed=env.seed, preference=env.preference,
                **trainer.environment_kwargs(),
            ) for env in environments]
            # map preserves submitted episode order, independent of completion.
            episodes = list(self.pool.map(_worker_episode,
                                         [(snapshot, spec) for spec in specifications], chunksize=1))
            result = concatenate_episodes(episodes)
        elapsed = time.perf_counter() - started
        self.last_metrics = dict(
            collection_seconds=elapsed, rollout_steps_per_second=len(result["rewards"]) / max(elapsed, 1e-9),
            episodes_per_second=len(environments) / max(elapsed, 1e-9),
            active_workers=min(self.workers, len(environments)),
        )
        return result
