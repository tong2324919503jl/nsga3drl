from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .advantages import generalized_advantages
from .environment import CHILD_FEATURE_NAMES, OperatorSelectionEnv


OPERATOR_NAMES = ("swap", "inversion", "relocate", "separator_shift")


class PopulationActorCritic(nn.Module):
    """Original architecture, retained for loading existing checkpoints."""

    def __init__(self, observation_size: int, action_count: int, hidden_size: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.policy = nn.Linear(hidden_size, action_count)
        self.value = nn.Linear(hidden_size, 1)

    def forward(self, observations: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        hidden = self.encoder(observations)
        return Categorical(logits=self.policy(hidden)), self.value(hidden).squeeze(-1)


class ChildActorCritic(nn.Module):
    """Shared child actor and permutation-invariant generation critic."""

    def __init__(self, observation_size: int, child_size: int, action_count: int, hidden_size: int = 128):
        super().__init__()
        self.population_encoder = nn.Sequential(nn.Linear(observation_size, hidden_size), nn.Tanh())
        self.child_encoder = nn.Sequential(nn.Linear(child_size, hidden_size), nn.Tanh())
        self.preference_encoder = nn.Sequential(nn.Linear(2, 16), nn.Tanh())
        self.actor = nn.Sequential(
            nn.Linear(hidden_size * 2 + 16, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, action_count),
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_size * 2 + 16, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1),
        )

    def forward(self, observations: torch.Tensor, children: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        population = self.population_encoder(observations)
        encoded_children = self.child_encoder(children)
        preference = self.preference_encoder(observations[..., 11:13])
        context = torch.cat([population, preference], dim=-1)
        expanded = context.unsqueeze(-2).expand(*encoded_children.shape[:-1], context.shape[-1])
        logits = self.actor(torch.cat([expanded, encoded_children], dim=-1))
        pooled = encoded_children.mean(dim=-2)
        values = self.critic(torch.cat([context, pooled], dim=-1)).squeeze(-1)
        return Categorical(logits=logits), values


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    epochs: int = 4
    entropy_coefficient: float = 0.05
    value_coefficient: float = 0.5
    target_kl: float = 0.03
    max_grad_norm: float = 1.0
    reward_mode: str = "preference"
    preference_reward_weight: float = 1.0

    def __post_init__(self) -> None:
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if not 0 < self.clip_ratio < 1:
            raise ValueError("clip_ratio must be in (0, 1)")
        if not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        for name in ("learning_rate", "max_grad_norm"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("entropy_coefficient", "value_coefficient", "target_kl", "preference_reward_weight"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.reward_mode not in ("legacy_hv", "hv", "preference"):
            raise ValueError("unknown reward mode")


class PPOTrainer:
    def __init__(
        self, observation_size: int, action_count: int, config: PPOConfig | None = None,
        device: str = "cpu", seed: int = 0, policy_kind: str = "child", hidden_size: int = 128,
        child_observation_size: int = OperatorSelectionEnv.child_observation_size,
    ):
        if policy_kind not in ("child", "population", "legacy"):
            raise ValueError("policy_kind must be child, population or legacy")
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.seed = seed
        self.policy_kind = policy_kind
        self.observation_size = observation_size
        self.action_count = action_count
        self.hidden_size = hidden_size
        self.child_observation_size = child_observation_size
        if policy_kind == "child" and (observation_size != OperatorSelectionEnv.observation_size or
                                       child_observation_size != OperatorSelectionEnv.child_observation_size):
            raise ValueError("child policy requires the versioned population and child feature layouts")
        self.set_seed(seed)
        self.model = (
            ChildActorCritic(observation_size, child_observation_size, action_count, hidden_size)
            if policy_kind == "child" else PopulationActorCritic(observation_size, action_count, hidden_size)
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)

    @staticmethod
    def set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def model_spec(self) -> dict:
        return dict(
            observation_size=self.observation_size, action_count=self.action_count,
            policy_kind=self.policy_kind, hidden_size=self.hidden_size,
            child_observation_size=self.child_observation_size,
        )

    def environment_kwargs(self) -> dict:
        return dict(reward_mode=self.config.reward_mode,
                    preference_reward_weight=self.config.preference_reward_weight)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = dict(
            format_version=2, model_state=self.model.state_dict(),
            optimizer_state=self.optimizer.state_dict(), config=asdict(self.config),
            seed=self.seed, child_feature_names=CHILD_FEATURE_NAMES, **self.model_spec(),
        )
        # Atomic replacement leaves the previous checkpoint readable on interruption.
        temporary = path.with_name(path.name + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "PPOTrainer":
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        version = checkpoint.get("format_version", 1)
        if version not in (1, 2):
            raise ValueError(f"unsupported checkpoint format: {version}")
        config = dict(checkpoint["config"])
        if version == 1:
            config.setdefault("reward_mode", "legacy_hv")
        kind = checkpoint.get("policy_kind", "legacy")
        if kind == "child" and tuple(checkpoint.get("child_feature_names", ())) != CHILD_FEATURE_NAMES:
            raise ValueError("checkpoint child feature schema is incompatible")
        hidden_size = (checkpoint["model_state"]["encoder.0.weight"].shape[0]
                       if version == 1 else checkpoint["hidden_size"])
        trainer = cls(
            checkpoint["observation_size"], checkpoint["action_count"], PPOConfig(**config),
            device=device, seed=checkpoint.get("seed", 0), policy_kind=kind,
            hidden_size=hidden_size,
            child_observation_size=checkpoint.get("child_observation_size", OperatorSelectionEnv.child_observation_size),
        )
        trainer.model.load_state_dict(checkpoint["model_state"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state"])
        return trainer

    def _forward(self, observations: torch.Tensor, children: torch.Tensor | None = None):
        if self.policy_kind == "child":
            if children is None:
                raise ValueError("child-conditioned policy requires pre-mutation child features")
            return self.model(observations, children)
        return self.model(observations)

    @torch.no_grad()
    def operator_probabilities(self, observation: np.ndarray, children: np.ndarray | None = None) -> np.ndarray:
        observations = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        child_tensor = (None if children is None else
                        torch.as_tensor(children, dtype=torch.float32, device=self.device).unsqueeze(0))
        distribution, _ = self._forward(observations, child_tensor)
        return distribution.probs.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def act_population(
        self, observation: np.ndarray, child_count: int, children: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        observations = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        child_tensor = (None if children is None else
                        torch.as_tensor(children, dtype=torch.float32, device=self.device).unsqueeze(0))
        distribution, value = self._forward(observations, child_tensor)
        probabilities = distribution.probs.squeeze(0).cpu().numpy()
        if self.policy_kind != "child":
            probabilities = np.broadcast_to(probabilities, (child_count, self.action_count))
        if probabilities.shape != (child_count, self.action_count):
            raise ValueError("one child feature vector is required per offspring")
        if rng is None:
            actions = (distribution.sample().squeeze(0) if self.policy_kind == "child" else
                       distribution.sample((child_count,)).squeeze(-1))
        else:
            # Episode-local RNG makes actions independent of worker scheduling.
            cumulative = np.cumsum(probabilities, axis=-1, dtype=np.float64)
            cumulative /= cumulative[:, -1:]
            # Right-sided inverse CDF skips zero-probability entries even if
            # the RNG returns exactly zero (a valid value in [0, 1)).
            sampled = (rng.random(child_count)[:, None] >= cumulative).sum(axis=-1)
            actions = torch.as_tensor(sampled, dtype=torch.int64, device=self.device)
        expanded = (distribution if self.policy_kind == "child" else
                    Categorical(logits=distribution.logits.expand(child_count, -1)))
        log_probs = expanded.log_prob(actions).reshape(-1)
        return actions.reshape(-1).cpu().numpy(), log_probs.cpu().numpy(), float(value.item())

    @torch.no_grad()
    def act(self, observation: np.ndarray) -> tuple[int, float, float]:
        actions, logs, value = self.act_population(observation, 1)
        return int(actions[0]), float(logs[0]), value

    def greedy_action(self, observation: np.ndarray) -> int:
        return int(self.operator_probabilities(observation).argmax())

    def greedy_actions(
        self, observation: np.ndarray, child_count: int, children: np.ndarray | None = None,
    ) -> np.ndarray:
        probabilities = self.operator_probabilities(observation, children)
        if self.policy_kind == "child":
            return probabilities.argmax(axis=-1).astype(int)
        # Preserve the historical evaluation rule only for historical models.
        if self.policy_kind != "legacy":
            return np.full(child_count, int(probabilities.argmax()), dtype=int)
        if child_count < self.action_count:
            raise ValueError("child_count must be at least the number of mutation operators")
        raw = probabilities * (child_count - self.action_count)
        counts = np.floor(raw).astype(int) + 1
        leftover = child_count - int(counts.sum())
        counts[np.argsort(-(raw - np.floor(raw)), kind="stable")[:leftover]] += 1
        return np.repeat(np.arange(self.action_count), counts)

    def select_actions(
        self, environment: OperatorSelectionEnv, observation: np.ndarray,
        rng: np.random.Generator | None = None, deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        children = environment.prepare_children() if self.policy_kind == "child" else None
        probabilities = self.operator_probabilities(observation, children)
        if deterministic or self.policy_kind == "legacy":
            actions = self.greedy_actions(observation, environment.population_size, children)
        else:
            actions, _, _ = self.act_population(observation, environment.population_size, children, rng)
        mean_probabilities = probabilities.mean(axis=0) if probabilities.ndim == 2 else probabilities
        return actions, mean_probabilities

    def preferred_index(self, environment: OperatorSelectionEnv) -> int:
        if self.config.reward_mode != "legacy_hv":
            return environment.preferred_index()
        from ..algorithms.nsga3 import NSGA3Result
        algorithm = environment.algorithm
        return NSGA3Result(algorithm.population, algorithm.objectives, algorithm.history).preferred_index(
            environment.preference
        )

    def collect(self, environments: list[OperatorSelectionEnv]) -> dict[str, np.ndarray]:
        from .rollout import collect_episode, concatenate_episodes
        return concatenate_episodes([collect_episode(self, environment) for environment in environments])

    def update(self, rollout: dict[str, np.ndarray]) -> dict[str, float]:
        self.model.train()
        rewards = rollout["rewards"].astype(np.float32)
        values = rollout["values"].astype(np.float32)
        advantages, returns = generalized_advantages(
            rewards, values, rollout["dones"], self.config.gamma, self.config.gae_lambda,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        tensors = {key: torch.as_tensor(rollout[key], device=self.device)
                   for key in ("observations", "actions", "log_probs")}
        children = (torch.as_tensor(rollout["children"], dtype=torch.float32, device=self.device)
                    if self.policy_kind == "child" else None)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        old_logs = tensors["log_probs"].float()
        old_joint = old_logs.sum(dim=-1) if old_logs.ndim == 2 else old_logs
        records = []
        early_stopped = False
        for _ in range(self.config.epochs):
            distribution, predicted_values = self._forward(tensors["observations"].float(), children)
            actions = tensors["actions"].long()
            if self.policy_kind != "child" and actions.ndim == 2:
                distribution = Categorical(logits=distribution.logits.unsqueeze(1).expand(-1, actions.shape[1], -1))
            logs = distribution.log_prob(actions)
            joint = logs.sum(dim=-1) if logs.ndim == 2 else logs
            log_ratio = joint - old_joint
            # Joint clipping treats the entire offspring action vector as the
            # environment action. Never average logs or clip each child separately.
            ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
            approximate_kl = ((ratio - 1.0) - log_ratio).mean()
            if self.config.target_kl > 0 and float(approximate_kl.detach()) > self.config.target_kl:
                early_stopped = True
                break
            clipped = ratio.clamp(1 - self.config.clip_ratio, 1 + self.config.clip_ratio)
            policy_loss = -torch.minimum(ratio * advantages_t, clipped * advantages_t).mean()
            value_loss = nn.functional.mse_loss(predicted_values, returns_t)
            entropy = distribution.entropy().mean()
            loss = policy_loss + self.config.value_coefficient * value_loss - self.config.entropy_coefficient * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PPO loss")
            self.optimizer.zero_grad()
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
            )
            self.optimizer.step()
            records.append(dict(
                loss=float(loss.detach()), policy_loss=float(policy_loss.detach()),
                value_loss=float(value_loss.detach()), entropy=float(entropy.detach()),
                approximate_kl=float(approximate_kl.detach()),
                clip_fraction=float(((ratio - 1).abs() > self.config.clip_ratio).float().mean().detach()),
                gradient_norm=float(gradient_norm),
            ))
        if not records:
            raise ValueError("rollout policy differs from the current policy before the first PPO update")
        with torch.no_grad():
            _, final_values = self._forward(tensors["observations"].float(), children)
            residual = returns_t - final_values
            variance = returns_t.var(unbiased=False)
            explained = (1 - residual.var(unbiased=False) / variance).item() if variance.item() > 1e-12 else 0.0
        metrics = {key: float(np.mean([record[key] for record in records])) for key in records[0]}
        metrics.update(mean_reward=float(rewards.mean()), explained_variance=float(explained),
                       epochs_completed=len(records), kl_early_stop=early_stopped)
        return metrics
