from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class BenchmarkProtocol:
    training_seeds: tuple[int, ...]
    validation_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]

    def validate(self) -> None:
        if not 30 <= len(self.training_seeds) <= 50:
            raise ValueError("training seed count must be between 30 and 50")
        if len(set(self.training_seeds)) != len(self.training_seeds):
            raise ValueError("training seeds must be distinct")
        if len(set(self.validation_seeds)) != len(self.validation_seeds):
            raise ValueError("validation seeds must be distinct")
        if len(set(self.test_seeds)) != len(self.test_seeds):
            raise ValueError("test seeds must be distinct")
        groups = (
            set(self.training_seeds),
            set(self.validation_seeds),
            set(self.test_seeds),
        )
        if any(groups[left] & groups[right]
               for left in range(3) for right in range(left + 1, 3)):
            raise ValueError("training, validation, and test seed ranges must not overlap")

    def as_dict(self) -> dict:
        self.validate()
        return asdict(self)


ABLATION_VARIANTS = {
    "baseline_full": {
        "action_masks": True,
        "coordination": "coordinated",
        "ignore_disruptions": False,
        "observation_variant": "full",
        "reward_mode": "full",
    },
    "no_action_masks": {
        "action_masks": False,
        "coordination": "lowest_id",
        "ignore_disruptions": False,
        "observation_variant": "full",
        "reward_mode": "full",
    },
    "no_matching": {
        "action_masks": True,
        "coordination": "random",
        "ignore_disruptions": False,
        "observation_variant": "full",
        "reward_mode": "full",
    },
    "ignore_disruptions": {
        "action_masks": True,
        "coordination": "coordinated",
        "ignore_disruptions": True,
        "observation_variant": "full",
        "reward_mode": "full",
    },
    "platform_only_state": {
        "action_masks": True,
        "coordination": "coordinated",
        "ignore_disruptions": False,
        "observation_variant": "platform_only",
        "reward_mode": "full",
    },
    "queue_reduced_state": {
        "action_masks": True,
        "coordination": "coordinated",
        "ignore_disruptions": False,
        "observation_variant": "queue_reduced",
        "reward_mode": "full",
    },
    "throughput_reward": {
        "action_masks": True,
        "coordination": "coordinated",
        "ignore_disruptions": False,
        "observation_variant": "full",
        "reward_mode": "throughput",
    },
    "queue_wait_reward": {
        "action_masks": True,
        "coordination": "coordinated",
        "ignore_disruptions": False,
        "observation_variant": "full",
        "reward_mode": "queue_wait",
    },
}


STRONG_OPTIMIZATION_BASELINES = (
    "maximum_weight_matching",
    "lookahead_matching",
    "milp_assignment",
)


def default_benchmark_protocol() -> BenchmarkProtocol:
    return BenchmarkProtocol(
        training_seeds=tuple(range(11, 51)),
        validation_seeds=tuple(range(510001, 510011)),
        test_seeds=tuple(range(610001, 610011)),
    )


def protocol_from_seeds(
    training_seeds: Iterable[int],
    validation_seeds: Iterable[int],
    test_seeds: Iterable[int],
) -> BenchmarkProtocol:
    protocol = BenchmarkProtocol(
        tuple(int(seed) for seed in training_seeds),
        tuple(int(seed) for seed in validation_seeds),
        tuple(int(seed) for seed in test_seeds),
    )
    protocol.validate()
    return protocol
