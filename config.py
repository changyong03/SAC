from dataclasses import dataclass

@dataclass
class SacConfig:
    env_name : str = "Hopper-v5"
    gamma: float = 0.99
    lr: float = 3e-4
    tau: float = 0.005
    start_steps: int = 2000
    update_after: int = 2000
    update_every: int = 1
    alpha: float = 1.0
    hidden: int = 256
    buffer_size : int = 1000000
    batch_size : int = 256
    max_steps : int = 1000000
