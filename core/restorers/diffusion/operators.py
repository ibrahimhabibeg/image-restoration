import numpy as np
import torch
import torch.nn.functional as F


def numpy_to_torch(
    image: np.ndarray,
    device: torch.device,
    scale_neg1_1: bool = False,
) -> torch.Tensor:
    clipped = np.clip(image, 0.0, 1.0).astype(np.float32)
    tensor = torch.from_numpy(clipped).permute(2, 0, 1).unsqueeze(0).to(device)
    if scale_neg1_1:
        tensor = tensor * 2.0 - 1.0
    return tensor


def torch_to_numpy(tensor: torch.Tensor, from_neg1_1: bool = False) -> np.ndarray:
    x = tensor.detach().cpu().float()
    if from_neg1_1:
        x = (x + 1.0) / 2.0
    x = x.clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).numpy()
    return np.ascontiguousarray(x, dtype=np.float32)


def psf_to_kernel(psf: np.ndarray, device: torch.device) -> torch.Tensor:
    flipped = np.array(psf[::-1, ::-1], dtype=np.float32, copy=True)
    kernel = torch.from_numpy(flipped).to(device)
    return kernel.view(1, 1, psf.shape[0], psf.shape[1]).repeat(3, 1, 1, 1)


def circular_pad(x: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    if pad_h > 0:
        x = torch.cat([x[:, :, -pad_h:, :], x, x[:, :, :pad_h, :]], dim=2)
    if pad_w > 0:
        x = torch.cat([x[:, :, :, -pad_w:], x, x[:, :, :, :pad_w]], dim=3)
    return x


def apply_psf_torch(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    kh, kw = kernel.shape[-2], kernel.shape[-1]
    if kh == 1 and kw == 1:
        return x
    padded = circular_pad(x, kh // 2, kw // 2)
    return F.conv2d(padded, kernel, groups=3)
