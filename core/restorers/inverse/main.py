from dataclasses import dataclass, field

import numpy as np

from core.degradations import BlurModel, NoBlur, NoiseModel


@dataclass
class InverseParams:
    pass


@dataclass
class BlindInverseParams:
    assumed_blur: BlurModel = field(default_factory=NoBlur)


def restore(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    noise: NoiseModel,
    params: InverseParams | None = None,
) -> np.ndarray:
    return degraded_img.copy()


def restore_blind(
    degraded_img: np.ndarray,
    params: BlindInverseParams | None = None,
) -> np.ndarray:
    return degraded_img.copy()
