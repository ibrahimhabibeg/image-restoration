from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


@dataclass
class MetricResult:
    psnr: float
    ssim: float
    lpips: float
    runtime_sec: float | None = None


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@lru_cache(maxsize=1)
def _get_lpips_model() -> tuple[LearnedPerceptualImagePatchSimilarity, torch.device]:
    device = _get_device()
    model = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device).eval()
    return model, device


def _to_lpips_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    clipped = np.clip(image, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(clipped).permute(2, 0, 1).unsqueeze(0).to(device)


def compute_psnr(clean: np.ndarray, restored: np.ndarray) -> float:
    restored_clipped = np.clip(restored, 0.0, 1.0).astype(np.float32)
    if np.array_equal(clean, restored_clipped):
        return float("inf")
    return float(peak_signal_noise_ratio(clean, restored_clipped, data_range=1.0))


def compute_ssim(clean: np.ndarray, restored: np.ndarray) -> float:
    restored_clipped = np.clip(restored, 0.0, 1.0).astype(np.float32)
    return float(
        structural_similarity(clean, restored_clipped, data_range=1.0, channel_axis=-1)
    )


def compute_lpips(clean: np.ndarray, restored: np.ndarray) -> float:
    model, device = _get_lpips_model()
    clean_t = _to_lpips_tensor(clean, device)
    restored_t = _to_lpips_tensor(restored, device)
    with torch.inference_mode():
        model.reset()
        score = model(clean_t, restored_t)
    return float(score.item())


def evaluate_restoration(
    clean: np.ndarray,
    restored: np.ndarray,
    runtime_sec: float | None = None,
) -> MetricResult:
    return MetricResult(
        psnr=compute_psnr(clean, restored),
        ssim=compute_ssim(clean, restored),
        lpips=compute_lpips(clean, restored),
        runtime_sec=runtime_sec,
    )
