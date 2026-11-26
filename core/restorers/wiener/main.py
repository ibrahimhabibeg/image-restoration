from dataclasses import dataclass, field

import numpy as np

from core.degradations import BlurModel, NoBlur, NoiseModel


@dataclass
class WienerParams:
    pass


@dataclass
class BlindWienerParams:
    assumed_blur: BlurModel = field(default_factory=NoBlur)
    auto_k: bool = True
    k: float = 0.01


def restore(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    noise: NoiseModel,
    params: WienerParams | None = None,
) -> np.ndarray:
    return degraded_img.copy()


def restore_blind(
    degraded_img: np.ndarray,
    params: BlindWienerParams | None = None,
) -> np.ndarray:
    return degraded_img.copy()
