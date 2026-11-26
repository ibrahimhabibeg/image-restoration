from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


class BlurModel:
    def get_psf(self) -> np.ndarray:
        return np.ones((1, 1), dtype=np.float32)

    def apply(self, image: np.ndarray) -> np.ndarray:
        return image.copy()


@dataclass
class NoBlur(BlurModel):
    pass


@dataclass
class GaussianBlur(BlurModel):
    sigma: float = 1.5
    kernel_size: int = 15


@dataclass
class MotionBlur(BlurModel):
    length: int = 15
    angle: float = 0.0


@dataclass
class DefocusBlur(BlurModel):
    radius: int = 5


class NoiseModel:
    def apply(
        self, image: np.ndarray, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        return image.copy()


@dataclass
class NoNoise(NoiseModel):
    pass


@dataclass
class GaussianNoise(NoiseModel):
    sigma: float = 0.05


@dataclass
class PoissonNoise(NoiseModel):
    peak: float = 50.0


@dataclass
class LowLightGamma:
    gamma: float = 2.2

    def apply(self, image: np.ndarray) -> np.ndarray:
        return image.copy()


@dataclass
class SaltAndPepperNoise:
    prob: float = 0.05

    def apply(
        self, image: np.ndarray, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        return image.copy()


@dataclass
class JpegCompression:
    quality: int = 20

    def apply(self, image: np.ndarray) -> np.ndarray:
        return image.copy()


DegradationStep = (
    BlurModel | NoiseModel | LowLightGamma | SaltAndPepperNoise | JpegCompression
)


def degrade_known(
    image: np.ndarray,
    blur: BlurModel,
    noise: NoiseModel,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blurred = blur.apply(image)
    return noise.apply(blurred, rng=rng)


def degrade_blind(
    image: np.ndarray,
    steps: Sequence[DegradationStep],
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = image.copy()
    for step in steps:
        if isinstance(step, (NoiseModel, SaltAndPepperNoise)):
            result = step.apply(result, rng=rng)
        else:
            result = step.apply(result)
    return result
