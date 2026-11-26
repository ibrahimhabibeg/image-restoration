from dataclasses import dataclass

import numpy as np

from core.degradations import BlurModel, NoiseModel


@dataclass
class DiffusionParams:
    guidance_scale: float = 0.5
    num_steps: int = 100
    seed: int | None = None


@dataclass
class BlindDiffusionParams:
    strength: float = 0.4
    num_steps: int = 50
    seed: int | None = None


def restore(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    noise: NoiseModel,
    params: DiffusionParams | None = None,
) -> np.ndarray:
    return degraded_img.copy()


def restore_blind(
    degraded_img: np.ndarray,
    params: BlindDiffusionParams | None = None,
) -> np.ndarray:
    return degraded_img.copy()
