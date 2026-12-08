from dataclasses import dataclass, field

import numpy as np

from ...degradations import BlurModel, NoBlur, NoiseModel


@dataclass
class InverseParams:
    epsilon: float = 1e-6


@dataclass
class BlindInverseParams:
    assumed_blur: BlurModel = field(default_factory=NoBlur)
    epsilon: float = 1e-6


def _inverse_filter(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    epsilon: float,
) -> np.ndarray:
    """
    Restore an image using frequency-domain inverse filtering.
    """

    image = np.asarray(degraded_img, dtype=np.float32)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3).")

    if not np.isfinite(image).all():
        raise ValueError("Input image contains invalid values.")

    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero.")

    height, width, _ = image.shape

    psf = np.asarray(degradation.get_psf(), dtype=np.float32)

    if psf.ndim != 2 or not np.isfinite(psf).all():
        raise ValueError("PSF must be a finite 2D array.")

    if not np.isclose(psf.sum(), 1.0):
        raise ValueError("PSF must be normalized to sum to 1.")

    if psf.shape == (1, 1):
        return np.clip(image, 0.0, 1.0).astype(np.float32)

    # Center the PSF in an image-sized array.
    padded_psf = np.zeros((height, width), dtype=np.float32)

    kh, kw = psf.shape
    if kh > height or kw > width:
        raise ValueError("PSF dimensions cannot exceed image dimensions.")

    padded_psf[:kh, :kw] = psf

    # Move the PSF center to the origin before computing its FFT.
    padded_psf = np.roll(
        padded_psf,
        shift=(-(kh // 2), -(kw // 2)),
        axis=(0, 1),
    )

    # Frequency response of the degradation model.
    H = np.fft.fft2(padded_psf)

    # Avoid unstable division where H is close to zero.
    safe_H = np.where(
        np.abs(H) < epsilon,
        epsilon * np.exp(1j * np.angle(H)),
        H,
    )

    restored = np.empty_like(image, dtype=np.float32)

    for channel in range(3):
        G = np.fft.fft2(image[:, :, channel])

        # Inverse filtering: F_hat = G / H.
        F_hat = G / safe_H

        restored_channel = np.fft.ifft2(F_hat).real
        restored[:, :, channel] = restored_channel.astype(np.float32)

    return np.clip(restored, 0.0, 1.0).astype(np.float32)


def restore(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    noise: NoiseModel,
    params: InverseParams | None = None,
) -> np.ndarray:
    params = params if params is not None else InverseParams()

    return _inverse_filter(
        degraded_img,
        degradation,
        params.epsilon,
    )


def restore_blind(
    degraded_img: np.ndarray,
    params: BlindInverseParams | None = None,
) -> np.ndarray:
    params = params if params is not None else BlindInverseParams()

    return _inverse_filter(
        degraded_img,
        params.assumed_blur,
        params.epsilon,
    )
