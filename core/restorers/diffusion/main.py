from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from core.degradations import BlurModel, NoiseModel

from .dps import run_dps
from .sdedit import run_sdedit


@dataclass
class DiffusionParams:
    guidance_scale: float = 0.8
    num_steps: int = 100
    seed: int | None = None
    on_step: Callable[[np.ndarray], None] | None = None


@dataclass
class BlindDiffusionParams:
    strength: float = 0.4
    num_steps: int = 50
    seed: int | None = None
    on_step: Callable[[np.ndarray], None] | None = None


def restore(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    noise: NoiseModel,
    params: DiffusionParams | None = None,
) -> np.ndarray:
    params = params if params is not None else DiffusionParams()
    return run_dps(
        degraded_img,
        degradation=degradation,
        noise=noise,
        guidance_scale=params.guidance_scale,
        num_steps=params.num_steps,
        seed=params.seed,
        on_step=params.on_step,
    )


def restore_blind(
    degraded_img: np.ndarray,
    params: BlindDiffusionParams | None = None,
) -> np.ndarray:
    params = params if params is not None else BlindDiffusionParams()
    return run_sdedit(
        degraded_img,
        strength=params.strength,
        num_steps=params.num_steps,
        seed=params.seed,
        on_step=params.on_step,
    )
