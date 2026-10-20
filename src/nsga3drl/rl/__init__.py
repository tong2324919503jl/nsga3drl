from .environment import OperatorSelectionEnv

__all__ = ["OperatorSelectionEnv", "PPOTrainer"]


def __getattr__(name):
    # Environment/data checks do not require the optional PyTorch dependency.
    if name == "PPOTrainer":
        from .ppo import PPOTrainer

        return PPOTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
