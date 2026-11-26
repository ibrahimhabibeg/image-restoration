from collections.abc import Callable

import numpy as np
import torch

from core.degradations import BlurModel, NoiseModel, PoissonNoise

from .operators import apply_psf_torch, numpy_to_torch, psf_to_kernel, torch_to_numpy
from .prior import get_prior


def _measurement_loss(
    y: torch.Tensor,
    y_hat: torch.Tensor,
    noise: NoiseModel,
) -> torch.Tensor:
    diff = 2.0 * (y - y_hat)
    if isinstance(noise, PoissonNoise):
        weights = 1.0 / torch.sqrt(torch.clamp(y, min=1e-2))
        weights = weights / weights.mean()
        diff = diff * weights
    return torch.sqrt(torch.sum(diff * diff) + 1e-8)


def run_dps(
    degraded_img: np.ndarray,
    degradation: BlurModel,
    noise: NoiseModel,
    guidance_scale: float = 0.8,
    num_steps: int = 100,
    seed: int | None = None,
    on_step: Callable[[np.ndarray], None] | None = None,
) -> np.ndarray:
    prior = get_prior()
    scheduler = prior.make_scheduler(num_steps)
    step_scale = guidance_scale * (scheduler.config.num_train_timesteps / num_steps)

    y = numpy_to_torch(degraded_img, prior.device, scale_neg1_1=False)
    kernel = psf_to_kernel(degradation.get_psf(), prior.device)

    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)

    x_t = torch.randn(y.shape, generator=generator, dtype=y.dtype).to(prior.device)
    if on_step is not None:
        on_step(torch_to_numpy(x_t, from_neg1_1=True))

    timesteps = scheduler.timesteps
    stride = max(1, len(timesteps) // 24)
    for idx, t in enumerate(timesteps):
        x_in = x_t.detach().requires_grad_(True)
        noise_pred = prior.predict_noise(x_in, t)

        alpha_bar = scheduler.alphas_cumprod[t].to(prior.device)
        x0_hat = (x_in - torch.sqrt(1.0 - alpha_bar) * noise_pred) / torch.sqrt(
            alpha_bar
        )
        x0_01 = (x0_hat + 1.0) / 2.0

        y_hat = apply_psf_torch(x0_01, kernel)
        loss = _measurement_loss(y, y_hat, noise)
        grad = torch.autograd.grad(loss, x_in)[0]

        step_noise = torch.randn(x_t.shape, generator=generator, dtype=x_t.dtype).to(
            prior.device
        )
        x_prev = scheduler.step(
            noise_pred.detach(),
            t,
            x_t.detach(),
            eta=1.0,
            variance_noise=step_noise,
        ).prev_sample

        x_t = (x_prev - step_scale * grad).detach()
        if on_step is not None and (
            (idx + 1) % stride == 0 or idx == len(timesteps) - 1
        ):
            on_step(torch_to_numpy(x_t, from_neg1_1=True))

    return torch_to_numpy(x_t, from_neg1_1=True)
