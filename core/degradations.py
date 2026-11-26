import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, rotate

from core.images import array_to_pil


class BlurModel:
    def get_psf(self) -> np.ndarray:
        return np.ones((1, 1), dtype=np.float32)

    def apply(self, image: np.ndarray) -> np.ndarray:
        psf = self.get_psf()
        if psf.shape == (1, 1):
            return image.copy()
        blurred = convolve(image, psf[..., None], mode="wrap")
        return np.clip(blurred, 0.0, 1.0).astype(np.float32)


@dataclass
class NoBlur(BlurModel):
    pass


@dataclass
class GaussianBlur(BlurModel):
    sigma: float = 1.5
    kernel_size: int = 15

    def get_psf(self) -> np.ndarray:
        k = max(1, self.kernel_size | 1)
        coords = np.arange(-(k // 2), k // 2 + 1, dtype=np.float32)
        g = np.exp(-0.5 * (coords / self.sigma) ** 2)
        kernel = np.outer(g, g).astype(np.float32)
        return kernel / kernel.sum()


@dataclass
class MotionBlur(BlurModel):
    length: int = 15
    angle: float = 0.0

    def get_psf(self) -> np.ndarray:
        k = max(1, self.length | 1)
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0
        rotated = rotate(kernel, self.angle, reshape=False, order=1)
        rotated = np.clip(rotated, 0.0, None).astype(np.float32)
        return rotated / rotated.sum()


@dataclass
class DefocusBlur(BlurModel):
    radius: int = 5

    def get_psf(self) -> np.ndarray:
        r = max(1, self.radius)
        y, x = np.ogrid[-r : r + 1, -r : r + 1]
        kernel = ((x * x + y * y) <= r * r).astype(np.float32)
        return kernel / kernel.sum()


class NoiseModel:
    def apply(self, image: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        return image.copy()


@dataclass
class NoNoise(NoiseModel):
    pass


@dataclass
class GaussianNoise(NoiseModel):
    sigma: float = 0.05

    def apply(self, image: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng if rng is not None else np.random.default_rng()
        noise = rng.normal(0.0, self.sigma, size=image.shape).astype(np.float32)
        return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


@dataclass
class PoissonNoise(NoiseModel):
    peak: float = 50.0

    def apply(self, image: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng if rng is not None else np.random.default_rng()
        scaled = np.clip(image, 0.0, 1.0) * self.peak
        noisy = rng.poisson(scaled).astype(np.float32) / self.peak
        return np.clip(noisy, 0.0, 1.0).astype(np.float32)


@dataclass
class LowLightGamma:
    gamma: float = 2.2

    def apply(self, image: np.ndarray) -> np.ndarray:
        return np.power(np.clip(image, 0.0, 1.0), self.gamma).astype(np.float32)


@dataclass
class SaltAndPepperNoise:
    prob: float = 0.05

    def apply(self, image: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng if rng is not None else np.random.default_rng()
        noisy = image.copy()
        draw = rng.random(image.shape[:2])
        noisy[draw < self.prob / 2] = 0.0
        noisy[(draw >= self.prob / 2) & (draw < self.prob)] = 1.0
        return noisy


@dataclass
class JpegCompression:
    quality: int = 20

    def apply(self, image: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        array_to_pil(image).save(buf, format="JPEG", quality=int(self.quality))
        buf.seek(0)
        decoded = Image.open(buf).convert("RGB")
        return np.asarray(decoded, dtype=np.float32) / 255.0


DegradationStep = BlurModel | NoiseModel | LowLightGamma | SaltAndPepperNoise | JpegCompression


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
