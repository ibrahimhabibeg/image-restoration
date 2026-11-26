import numpy as np
import torch

from .operators import numpy_to_torch, torch_to_numpy
from .prior import get_prior


def run_sdedit(
    degraded_img: np.ndarray,
    strength: float = 0.4,
    num_steps: int = 50,
    seed: int | None = None,
) -> np.ndarray:
    prior = get_prior()
    scheduler = prior.make_scheduler(num_steps)

    timesteps = scheduler.timesteps
    steps_to_run = max(1, min(len(timesteps), int(round(strength * len(timesteps)))))
    active_timesteps = timesteps[-steps_to_run:]
    t_start = active_timesteps[0]

    x_init = numpy_to_torch(degraded_img, prior.device, scale_neg1_1=True)

    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    noise = torch.randn(x_init.shape, generator=generator, dtype=x_init.dtype).to(
        prior.device
    )

    x_t = scheduler.add_noise(x_init, noise, t_start.unsqueeze(0))

    with torch.inference_mode():
        for t in active_timesteps:
            noise_pred = prior.predict_noise(x_t, t)
            x_t = scheduler.step(noise_pred, t, x_t, eta=0.0).prev_sample

    return torch_to_numpy(x_t, from_neg1_1=True)
