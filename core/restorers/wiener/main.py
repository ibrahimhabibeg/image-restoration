from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import convolve

from core.degradations import (
    BlurModel,
    GaussianNoise,
    NoBlur,
    NoiseModel,
    PoissonNoise,
)

# Lowest K used when the image is (almost) noise free. With such a small K the
# Wiener filter behaves like the inverse filter, but never divides by zero.
MIN_K = 1e-6

# In blind mode the noise estimate can be far too low (e.g. JPEG removes the
# fine detail the estimator relies on) and the assumed blur may not match the
# real one. A larger floor keeps the filter from exploding in that case.
BLIND_MIN_K = 1e-2


@dataclass
class WienerParams:
    """Known-degradation mode.

    K is derived from the known noise model, so nothing needs to be set.
    Pass ``k`` only to override it manually.
    """

    k: float | None = None


@dataclass
class BlindWienerParams:
    assumed_blur: BlurModel = field(default_factory=NoBlur)
    auto_k: bool = True
    k: float = 0.01


def _psf_to_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Zero-pad the PSF to the image size, move its center to (0, 0), and FFT it.

    The result is H(u, v), the frequency response of the blur.
    """
    psf = np.asarray(psf, dtype=np.float32)

    if psf.ndim != 2 or not np.isfinite(psf).all():
        raise ValueError("PSF must be a finite 2D array.")

    height, width = shape
    kh, kw = psf.shape
    if kh > height or kw > width:
        raise ValueError("PSF dimensions cannot exceed image dimensions.")

    padded = np.zeros((height, width), dtype=np.float32)
    padded[:kh, :kw] = psf
    padded = np.roll(padded, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(padded)


def _known_noise_variance(image: np.ndarray, noise: NoiseModel) -> float:
    """Noise variance (sigma_n^2) taken from the known noise model."""
    if isinstance(noise, GaussianNoise):
        return float(noise.sigma**2)
    if isinstance(noise, PoissonNoise):
        # Poisson noise is signal dependent: var(x) = x / peak. Use the mean.
        return float(np.mean(np.clip(image, 0.0, 1.0)) / noise.peak)
    return 0.0


# Laplacian-difference mask used by Immerkaer's noise estimator. It cancels
# smooth image content, so what is left in its response is mostly noise.
_IMMERKAER_MASK = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32
)


def _estimated_noise_variance(image: np.ndarray) -> float:
    """Estimate sigma_n^2 from the degraded image itself (Immerkaer's method)."""
    height, width = image.shape[:2]
    sigmas = []
    for channel in range(image.shape[2]):
        response = convolve(image[:, :, channel], _IMMERKAER_MASK, mode="reflect")
        response = response[1:-1, 1:-1]
        sigma = np.sqrt(np.pi / 2.0) * np.abs(response).sum() / (6.0 * (height - 2) * (width - 2))
        sigmas.append(sigma)
    return float(np.mean(sigmas) ** 2)


def _nsr_from_variances(image: np.ndarray, noise_var: float) -> float:
    """K = noise power / signal power.

    The signal power is the variance of the observed image minus the noise
    variance, because  var(g) = var(f * h) + var(n).
    """
    total_var = float(np.var(image))
    signal_var = max(total_var - noise_var, 1e-8)
    return float(np.clip(noise_var / signal_var, MIN_K, 1e3))


def _wiener_filter(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    k: float,
) -> np.ndarray:
    """Parametric Wiener deconvolution in the frequency domain.

        F_hat(u, v) = conj(H) / (|H|^2 + K) * G(u, v)

    H is the blur's frequency response, G the FFT of the degraded channel and
    K the noise-to-signal power ratio. K -> 0 gives the inverse filter, a large
    K gives a strong low-pass (smooth) result.
    """
    image = np.asarray(degraded_img, dtype=np.float32)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3).")
    if not np.isfinite(image).all():
        raise ValueError("Input image contains invalid values.")
    if k <= 0:
        raise ValueError("K must be greater than zero.")

    psf = np.asarray(degradation.get_psf(), dtype=np.float32)
    if not np.isclose(psf.sum(), 1.0):
        raise ValueError("PSF must be normalized to sum to 1.")

    H = _psf_to_otf(psf, image.shape[:2])
    wiener_gain = np.conj(H) / (np.abs(H) ** 2 + k)
    # The DC term is the image mean, not noise: keep it exactly (H(0,0) = 1).
    wiener_gain[0, 0] = 1.0

    restored = np.empty_like(image, dtype=np.float32)
    for channel in range(3):
        G = np.fft.fft2(image[:, :, channel])
        restored[:, :, channel] = np.fft.ifft2(wiener_gain * G).real

    return np.clip(restored, 0.0, 1.0).astype(np.float32)


def restore(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    noise: NoiseModel,
    params: WienerParams | None = None,
) -> np.ndarray:
    params = params if params is not None else WienerParams()

    if params.k is not None:
        k = params.k
    else:
        noise_var = _known_noise_variance(degraded_img, noise)
        k = _nsr_from_variances(degraded_img, noise_var)

    return _wiener_filter(degraded_img, degradation, k)


def restore_blind(
    degraded_img: np.ndarray,
    params: BlindWienerParams | None = None,
) -> np.ndarray:
    params = params if params is not None else BlindWienerParams()

    if params.auto_k:
        noise_var = _estimated_noise_variance(degraded_img)
        k = _nsr_from_variances(degraded_img, noise_var)
        if params.assumed_blur.get_psf().shape != (1, 1):
            k = max(k, BLIND_MIN_K)
    else:
        k = params.k

    return _wiener_filter(degraded_img, params.assumed_blur, k)
