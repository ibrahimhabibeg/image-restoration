from pathlib import Path

import numpy as np
from PIL import Image

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "assets" / "samples"
IMAGE_SIZE = (256, 256)


def list_sample_images(samples_dir: Path = SAMPLES_DIR) -> list[Path]:
    return sorted(samples_dir.glob("*.png"))


def load_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if image.size != IMAGE_SIZE:
        image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def array_to_pil(image: np.ndarray) -> Image.Image:
    clipped = np.clip(image, 0.0, 1.0)
    uint8_image = np.rint(clipped * 255.0).astype(np.uint8)
    return Image.fromarray(uint8_image, mode="RGB")
