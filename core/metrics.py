from dataclasses import dataclass

import numpy as np


@dataclass
class MetricResult:
    psnr: float
    ssim: float
    lpips: float
    runtime_sec: float | None = None


def compute_psnr(clean: np.ndarray, restored: np.ndarray) -> float:
    return 0.0


def compute_ssim(clean: np.ndarray, restored: np.ndarray) -> float:
    return 0.0


def compute_lpips(clean: np.ndarray, restored: np.ndarray) -> float:
    return 0.0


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
