from __future__ import annotations

import numpy as np

from ..algorithms.nsga3 import NSGA3, non_dominated_sort
from ..data.schema import MTSPInstance
from ..problem.open_mtsp import OpenMTSPProblem
from ..problem.encoding import decode


CHILD_FEATURE_NAMES = (
    "distance", "variance", "distance_vs_parent_mean", "variance_vs_parent_mean",
    "distance_vs_parent_best", "variance_vs_parent_best",
    "route_min", "route_max", "route_std",
    "task_min", "task_max", "task_std", "edge_mean", "edge_max",
)


def population_features(algorithm: NSGA3, max_generations: int) -> np.ndarray:
    assert algorithm.objectives is not None
    objectives = algorithm.objectives
    current_hv = algorithm.current_hypervolume()
    reference = np.maximum(algorithm.hv_reference, 1e-9)
    # Use the fixed HV reference for this dynamic segment. Dividing each mean
    # by itself would make both mean features always equal to one.
    front_indices = non_dominated_sort(objectives)[0]
    front_size = len(front_indices)
    front = objectives[front_indices]
    front_range = _safe_range(front, reference)
    efficiency_extreme = front[np.argmin(front[:, 0])]
    fairness_extreme = front[np.argmin(front[:, 1])]
    return np.asarray([
        algorithm.generation / max(max_generations, 1),
        current_hv / max(float(algorithm.hv_reference.prod()), 1e-9),
        algorithm.last_hv_delta / max(abs(current_hv), 1e-9),
        objectives[:, 0].mean() / reference[0],
        objectives[:, 0].std() / reference[0],
        objectives[:, 0].min() / reference[0],
        objectives[:, 1].mean() / reference[1],
        objectives[:, 1].std() / reference[1],
        objectives[:, 1].min() / reference[1],
        front_size / len(objectives),
        len(np.unique(np.argmin(np.abs(objectives[:, 0, None] - np.linspace(objectives[:, 0].min(), objectives[:, 0].max(), 8)), axis=1))) / 8,
        algorithm.problem.instance.preference[0],
        algorithm.problem.instance.preference[1],
        front_range[0],
        front_range[1],
        efficiency_extreme[1] / reference[1],
        fairness_extreme[0] / reference[0],
        *algorithm.last_operator_credits.tolist(),
        *algorithm.last_operator_allocation.tolist(),
        algorithm.stagnation_generations / max(max_generations, 1),
    ], dtype=np.float32)


def _safe_range(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(2, dtype=float)
    return (values.max(axis=0) - values.min(axis=0)) / reference


class OperatorSelectionEnv:
    """One RL step equals one NSGA-III generation; action selects a mutation operator."""

    action_count = len(NSGA3.ACTIONS)
    observation_size = 26
    child_observation_size = len(CHILD_FEATURE_NAMES)

    def __init__(
        self,
        instance: MTSPInstance,
        population_size: int = 48,
        generations: int = 40,
        seed: int = 0,
        preference: tuple[float, float] | None = None,
        reward_mode: str = "legacy_hv",
        preference_reward_weight: float = 1.0,
    ):
        self.instance = instance
        self.population_size = population_size
        self.generations = generations
        self.seed = seed
        if generations < 1:
            raise ValueError("generations must be positive")
        if reward_mode not in ("legacy_hv", "hv", "preference"):
            raise ValueError("unknown reward mode")
        if not np.isfinite(preference_reward_weight) or preference_reward_weight < 0:
            raise ValueError("preference reward weight must be finite and non-negative")
        self.reward_mode = reward_mode
        self.preference_reward_weight = preference_reward_weight
        self._prepared: np.ndarray | None = None
        self._child_features: np.ndarray | None = None
        self.objective_scale: np.ndarray | None = None
        self.preference = preference if preference is not None else instance.preference
        if self.preference is None:
            raise ValueError("a preference must be present in the dataset or supplied to the environment")
        self.algorithm: NSGA3 | None = None

    def reset(self, seed: int | None = None) -> np.ndarray:
        actual_seed = self.seed if seed is None else seed
        # Dynamic events are deliberately excluded from the learning episode.
        # They are applied later by the execution-only insertion simulator.
        static_instance = self.instance.without_events().with_preference(self.preference)
        self.algorithm = NSGA3(OpenMTSPProblem(static_instance), self.population_size, seed=actual_seed)
        self.algorithm.initialize()
        self._prepared = self._child_features = None
        # Deterministic geometry bounds, independent of policy, preference and
        # initialization RNG. Every open solution has total length <= n * D.
        points = np.vstack([static_instance.vehicle_starts, static_instance.task_coordinates])
        diameter_bound = float(np.linalg.norm(np.ptp(points, axis=0)))
        distance_bound = max(static_instance.task_count * diameter_bound, 1.0)
        # Nonnegative route lengths with bounded sum imply this variance bound.
        m = static_instance.vehicle_count
        variance_bound = max(distance_bound ** 2 * (m - 1) / m ** 2, 1.0)
        # Characteristic scales for preference scalarization. Use separate
        # loose upper bounds only for the HV reference; otherwise variance
        # would be suppressed by a factor proportional to task_count squared.
        geometry_scale = max(diameter_bound, 1e-6)
        self.objective_scale = np.asarray([
            geometry_scale * max(np.sqrt(static_instance.task_count), 1),
            geometry_scale ** 2,
        ])
        if self.reward_mode != "legacy_hv":
            self.algorithm.hv_reference = np.asarray([distance_bound, variance_bound]) * 1.1
            self.algorithm.history.clear()
            self.algorithm._record()
        return population_features(self.algorithm, self.generations)

    def prepare_children(self) -> np.ndarray:
        """Cache crossover children; repeated policy reads do not consume RNG."""
        if self.algorithm is None or self.algorithm.generation >= self.generations:
            raise RuntimeError("reset an unfinished episode before preparing children")
        if self._child_features is not None:
            return self._child_features.copy()
        children, parent_objectives = self.algorithm.prepare_offspring()
        self._prepared = children
        instance = self.algorithm.problem.instance
        # Use natural route scale for network inputs, not the loose reward bound.
        points = np.vstack([instance.vehicle_starts, instance.task_coordinates])
        geometry = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-6)
        reference = np.asarray([geometry * max(np.sqrt(instance.task_count), 1), geometry ** 2])
        coordinate_indices = {int(task_id): index for index, task_id in enumerate(instance.task_ids)}
        features = []
        for child, parents in zip(children, parent_objectives):
            routes = decode(child, instance.vehicle_count)
            lengths, edges = [], []
            for vehicle, route in enumerate(routes):
                if route:
                    coordinates = instance.task_coordinates[[coordinate_indices[task_id] for task_id in route]]
                    path = np.vstack([instance.vehicle_starts[vehicle], coordinates])
                    route_edges = np.linalg.norm(np.diff(path, axis=0), axis=1)
                    edges.extend(route_edges.tolist())
                    lengths.append(float(route_edges.sum()))
                else:
                    lengths.append(0.0)
            lengths = np.asarray(lengths)
            counts = np.asarray([len(route) for route in routes], dtype=float)
            objective = np.asarray([lengths.sum(), lengths.var()])
            task_scale = max(instance.task_count / instance.vehicle_count, 1.0)
            features.append([
                *(objective / reference),
                *((objective - parents.mean(axis=0)) / reference),
                *((objective - parents.min(axis=0)) / reference),
                lengths.min() / geometry, lengths.max() / geometry, lengths.std() / geometry,
                counts.min() / task_scale, counts.max() / task_scale, counts.std() / task_scale,
                np.mean(edges) / geometry, np.max(edges) / geometry,
            ])
        self._child_features = np.asarray(features, dtype=np.float32)
        return self._child_features.copy()

    def preferred_cost(self, objectives: np.ndarray | None = None) -> float:
        if self.algorithm is None or self.objective_scale is None:
            raise RuntimeError("call reset before computing cost")
        values = self.algorithm.objectives if objectives is None else objectives
        return float(np.min((values / self.objective_scale) @ np.asarray(self.preference)))

    def preferred_index(self) -> int:
        if self.algorithm is None:
            raise RuntimeError("call reset before selecting a solution")
        # Restrict selection to the Pareto front, including endpoint tie cases.
        front = np.asarray(non_dominated_sort(self.algorithm.objectives)[0], dtype=int)
        costs = (self.algorithm.objectives[front] / self.objective_scale) @ np.asarray(self.preference)
        return int(front[np.argmin(costs)])

    def step(self, action: int | np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        if self.algorithm is None:
            raise RuntimeError("call reset before step")
        if self.algorithm.generation >= self.generations:
            raise RuntimeError("episode is finished; call reset")
        raw_actions = np.asarray(action)
        if (raw_actions.dtype.kind not in "iuf" or
                not np.isfinite(raw_actions).all() or
                not np.equal(raw_actions, np.floor(raw_actions)).all()):
            raise ValueError("actions must be finite integer operator indices")
        if np.any((raw_actions < 0) | (raw_actions >= self.action_count)):
            raise ValueError("invalid action")
        actions = raw_actions.astype(int)
        if actions.ndim == 0:
            if not 0 <= int(actions) < self.action_count:
                raise ValueError("invalid action")
            action_counts = np.bincount([int(actions)] * self.population_size, minlength=self.action_count)
        else:
            if actions.shape != (self.population_size,) or np.any((actions < 0) | (actions >= self.action_count)):
                raise ValueError("action vector must contain one valid action per offspring")
            action_counts = np.bincount(actions, minlength=self.action_count)
        before = self.algorithm.current_hypervolume()
        before_cost = self.preferred_cost()
        self.algorithm.step(int(actions) if actions.ndim == 0 else actions,
                            process_dynamic_events=False, prepared_offspring=self._prepared)
        self._prepared = self._child_features = None
        after = self.algorithm.current_hypervolume()
        hv_reward = ((after - before) / max(abs(before), 1e-9) if self.reward_mode == "legacy_hv"
                     else (after - before) / float(self.algorithm.hv_reference.prod()))
        preference_gain = before_cost - self.preferred_cost()
        reward = float(np.clip(hv_reward + (self.preference_reward_weight * preference_gain
                                           if self.reward_mode == "preference" else 0.0), -1.0, 1.0))
        done = self.algorithm.generation >= self.generations
        info = {
            "hypervolume": after,
            "generation": self.algorithm.generation,
            "operator": NSGA3.ACTIONS[int(actions)] if actions.ndim == 0 else "mixed",
            "operator_counts": {name: int(action_counts[index]) for index, name in enumerate(NSGA3.ACTIONS)},
            "operator_credits": dict(zip(NSGA3.ACTIONS, self.algorithm.last_operator_credits.tolist())),
            "events_injected": 0,
            "hv_reward": float(hv_reward),
            "preference_gain": preference_gain,
            "preferred_cost": self.preferred_cost(),
        }
        return population_features(self.algorithm, self.generations), reward, done, info
