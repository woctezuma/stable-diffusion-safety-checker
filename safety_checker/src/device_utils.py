import torch

# Reference:
# https://github.com/woctezuma/feature-extractor/blob/minimal/src/device_utils.py


def get_device() -> torch.device:
    """Return the best available device (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
