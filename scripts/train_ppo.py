from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

# Set before importing math libraries, including in spawn workers. Each process
# already parallelizes one expensive NSGA-III episode; nested BLAS pools hurt it.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch

from nsga3drl.data.generator import generate_instance
from nsga3drl.data.io import load_dataset
from nsga3drl.rl.environment import OperatorSelectionEnv
from nsga3drl.rl.ppo import PPOTrainer
from nsga3drl.rl.rollout import RolloutCollector, resolve_workers


class EpochSampler:
    """Without-replacement dataset sampler; every instance is visited per epoch."""

    def __init__(self, instances, rng: np.random.Generator):
        self.instances = instances
        self.rng = rng
        self.order = rng.permutation(len(instances))
        self.position = 0
        self.completed_epochs = 0

    def take(self, count: int):
        selected = []
        for _ in range(count):
            if self.position == len(self.order):
                self.order = self.rng.permutation(len(self.instances))
                self.position = 0
            selected.append(self.instances[int(self.order[self.position])])
            self.position += 1
            if self.position == len(self.order):
                self.completed_epochs += 1
        return selected


def entropy_coefficient(update_index: int, start: float, end: float, anneal_updates: int) -> float:
    if anneal_updates <= 1:
        return end
    progress = min(update_index / (anneal_updates - 1), 1.0)
    return start + (end - start) * progress


def evaluate_validation(
    trainer: PPOTrainer, instances, population: int, generations: int, seed: int,
    preference: tuple[float, float] | None = None, collector: RolloutCollector | None = None,
) -> dict[str, float]:
    """Fixed-seed on-policy validation; no optimizer or checkpoint writes."""
    environments = [OperatorSelectionEnv(
        instance, population_size=population, generations=generations, seed=seed + index,
        preference=preference, **trainer.environment_kwargs(),
    ) for index, instance in enumerate(instances)]
    started = time.perf_counter()
    rollout = trainer.collect(environments) if collector is None else collector.collect(trainer, environments)
    rewards = rollout["rewards"].reshape(len(instances), generations).sum(axis=1)
    return dict(mean_reward_sum=float(rewards.mean()), elapsed_seconds=time.perf_counter() - started,
                instances=len(instances))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a child-conditioned PPO mutation selector with parallel CPU rollouts.")
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--episodes-per-update", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0,
                        help="0: auto min(episodes-per-update, CPU cores minus 2); 1: serial. Never changes batch size.")
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--vehicles", type=int, default=3)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-kind", choices=("child", "population"), default=None,
                        help="New models default to child. population is the no-child-feature ablation.")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--reward-mode", choices=("preference", "hv", "legacy_hv"), default=None)
    parser.add_argument("--preference-reward-weight", type=float, default=None)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--preference", type=float, nargs=2, default=None, metavar=("EFFICIENCY", "FAIRNESS"))
    parser.add_argument("--dataset", help="Existing dataset directory; read only. Overrides tasks/vehicles.")
    parser.add_argument("--checkpoint", default="checkpoints/ppo_child_v2.pt")
    parser.add_argument("--resume", help="Restore architecture, model and optimizer; datasets are unchanged.")
    parser.add_argument("--metrics", help="JSON report path; defaults to <checkpoint>.train.json")
    parser.add_argument("--sampling", choices=("epoch", "random"), default="epoch")
    parser.add_argument("--entropy-start", type=float, default=0.05)
    parser.add_argument("--entropy-end", type=float, default=0.005)
    parser.add_argument("--entropy-anneal-updates", type=int)
    parser.add_argument("--validation-dataset")
    parser.add_argument("--validation-every", type=int, default=0)
    parser.add_argument("--validation-instances", type=int, default=10, help="0 uses all validation instances.")
    args = parser.parse_args()
    if min(args.updates, args.episodes_per_update, args.generations, args.hidden_size) < 1:
        parser.error("updates/episodes-per-update/generations/hidden-size must be positive")
    if args.workers < 0 or args.population < 4 or args.validation_every < 0 or args.validation_instances < 0:
        parser.error("workers/validation options must be non-negative and population at least 4")
    if args.seed < 0:
        parser.error("seed must be non-negative")
    for name in ("entropy_start", "entropy_end", "preference_reward_weight", "target_kl"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value < 0):
            parser.error(f"{name} must be finite and non-negative")
    anneal_updates = args.entropy_anneal_updates if args.entropy_anneal_updates is not None else args.updates
    if anneal_updates < 1:
        parser.error("--entropy-anneal-updates must be positive")
    cli_preference = tuple(args.preference) if args.preference is not None else None
    if cli_preference is not None and (not np.isfinite(cli_preference).all() or
                                      min(cli_preference) < 0 or not np.isclose(sum(cli_preference), 1)):
        parser.error("preference must contain finite non-negative weights summing to 1")
    torch.set_num_threads(1)
    if args.resume:
        trainer = PPOTrainer.load(args.resume)
        if args.policy_kind is not None and args.policy_kind != trainer.policy_kind:
            parser.error("resumed architecture cannot be changed; start a new checkpoint")
    else:
        trainer = PPOTrainer(
            OperatorSelectionEnv.observation_size, OperatorSelectionEnv.action_count,
            seed=args.seed, policy_kind=args.policy_kind or "child", hidden_size=args.hidden_size,
        )
    for name in ("reward_mode", "preference_reward_weight", "target_kl"):
        if getattr(args, name) is not None:
            setattr(trainer.config, name, getattr(args, name))
    dataset = load_dataset(args.dataset) if args.dataset else None
    if dataset and any(instance.events for instance in dataset):
        print("note: dynamic events stay outside PPO training", flush=True)
    rng = np.random.default_rng(args.seed)
    sampler = EpochSampler(dataset, rng) if dataset and args.sampling == "epoch" else None
    validation_set = load_dataset(args.validation_dataset) if args.validation_dataset else []
    if args.validation_instances > 0:
        validation_set = validation_set[:args.validation_instances]
    if args.validation_every and not validation_set:
        parser.error("--validation-every requires --validation-dataset")
    workers = resolve_workers(args.workers, args.episodes_per_update)
    print(f"policy={trainer.policy_kind} cpu_cores={os.cpu_count()} workers={workers} "
          f"episodes_per_update={args.episodes_per_update} threads_per_worker=1 "
          f"reward={trainer.config.reward_mode}", flush=True)
    if args.workers > workers:
        print(f"note: workers capped at {workers}; batch size is unchanged", flush=True)
    best_reward = float("-inf")
    best_checkpoint = Path(args.checkpoint).with_name(Path(args.checkpoint).stem + ".best.pt")
    metrics_path = Path(args.metrics) if args.metrics else Path(args.checkpoint).with_suffix(".train.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records = []

    def save_report() -> None:
        report = dict(
            mode="train", checkpoint=args.checkpoint, resume=args.resume, dataset=args.dataset,
            updates_requested=args.updates, updates_completed=len(records),
            episodes_per_update=args.episodes_per_update, generations=args.generations,
            population=args.population, sampling=args.sampling, seed=args.seed, policy_seed=trainer.seed,
            workers_requested=args.workers, workers=workers, cpu_cores=os.cpu_count(),
            threads_per_worker=1, policy_kind=trainer.policy_kind, model=trainer.model_spec(),
            config=asdict(trainer.config),
            reward_mode=trainer.config.reward_mode,
            preference_reward_weight=trainer.config.preference_reward_weight,
            entropy_start=args.entropy_start, entropy_end=args.entropy_end,
            entropy_anneal_updates=anneal_updates,
            dataset_epochs_completed=sampler.completed_epochs if sampler else None,
            validation_dataset=args.validation_dataset, validation_every=args.validation_every,
            best_validation_reward=best_reward if np.isfinite(best_reward) else None,
            best_checkpoint=str(best_checkpoint) if np.isfinite(best_reward) else None,
            elapsed_seconds=time.perf_counter() - started,
            projected_total_seconds_last=records[-1]["projected_total_seconds"] if records else 0, updates=records,
        )
        temporary = metrics_path.with_name(metrics_path.name + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(metrics_path)

    try:
        with RolloutCollector(workers) as collector:
            for update in range(args.updates):
                update_started = time.perf_counter()
                trainer.config.entropy_coefficient = entropy_coefficient(
                    update, args.entropy_start, args.entropy_end, anneal_updates,
                )
                selected = (
                    sampler.take(args.episodes_per_update) if sampler else
                    [dataset[int(index)] for index in rng.integers(0, len(dataset), size=args.episodes_per_update)]
                    if dataset else [generate_instance(
                        args.tasks, args.vehicles, args.seed + update * args.episodes_per_update + index,
                    ) for index in range(args.episodes_per_update)]
                )
                environments = [OperatorSelectionEnv(
                    instance, population_size=args.population, generations=args.generations,
                    seed=args.seed + update * args.episodes_per_update + index, preference=cli_preference,
                    **trainer.environment_kwargs(),
                ) for index, instance in enumerate(selected)]
                rollout = collector.collect(trainer, environments)
                collection_metrics = dict(collector.last_metrics)
                optimization_started = time.perf_counter()
                metrics = trainer.update(rollout)
                metrics.update(collection_metrics)
                metrics["optimization_seconds"] = time.perf_counter() - optimization_started
                trainer.save(args.checkpoint)
                metrics.update(
                    update=update + 1, rollout_steps=len(rollout["rewards"]),
                    dataset_epochs_completed=sampler.completed_epochs if sampler else None,
                    entropy_coefficient=trainer.config.entropy_coefficient,
                    mean_hv_reward=float(rollout["hv_rewards"].mean()),
                    mean_preference_gain=float(rollout["preference_gains"].mean()),
                )
                if args.validation_every and (update + 1) % args.validation_every == 0:
                    validation = evaluate_validation(
                        trainer, validation_set, args.population, args.generations,
                        args.seed + 10_000, cli_preference, collector,
                    )
                    metrics["validation"] = validation
                    if validation["mean_reward_sum"] > best_reward:
                        best_reward = validation["mean_reward_sum"]
                        trainer.save(best_checkpoint)
                        metrics["best_checkpoint_updated"] = True
                    print(f"validation update={update + 1} reward={validation['mean_reward_sum']:.6g}", flush=True)
                elapsed = time.perf_counter() - started
                metrics["elapsed_seconds"] = time.perf_counter() - update_started
                metrics["projected_total_seconds"] = elapsed / (update + 1) * args.updates
                records.append(metrics)
                save_report()
                print(
                    f"update={update + 1} reward={metrics['mean_reward']:.6g} "
                    f"entropy={metrics['entropy']:.4f} kl={metrics['approximate_kl']:.5f} "
                    f"collect={metrics['collection_seconds']:.2f}s optimize={metrics['optimization_seconds']:.2f}s "
                    f"steps_per_second={metrics['rollout_steps_per_second']:.2f} "
                    f"elapsed={metrics['elapsed_seconds']:.2f}s", flush=True,
                )
    finally:
        save_report()
    print(f"saved checkpoint={args.checkpoint}; metrics={metrics_path}", flush=True)


if __name__ == "__main__":
    main()
