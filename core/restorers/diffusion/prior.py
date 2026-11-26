from functools import lru_cache

import torch
from diffusers import DDIMScheduler, UNet2DModel

MODEL_ID = "google/ddpm-ema-celebahq-256"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DiffusionPrior:
    def __init__(self, model_id: str = MODEL_ID, device: torch.device | None = None):
        self.model_id = model_id
        self.device = device if device is not None else get_device()
        self.unet = UNet2DModel.from_pretrained(model_id).to(self.device).eval()
        self.unet.requires_grad_(False)
        self.scheduler_config = DDIMScheduler.from_pretrained(model_id).config

    def make_scheduler(self, num_steps: int) -> DDIMScheduler:
        scheduler = DDIMScheduler.from_config(self.scheduler_config)
        scheduler.set_timesteps(num_steps, device=self.device)
        return scheduler

    def predict_noise(self, x_t: torch.Tensor, t: torch.Tensor | int) -> torch.Tensor:
        out = self.unet(x_t, t).sample
        return out[:, :3]


@lru_cache(maxsize=1)
def get_prior(model_id: str = MODEL_ID) -> DiffusionPrior:
    return DiffusionPrior(model_id=model_id)
