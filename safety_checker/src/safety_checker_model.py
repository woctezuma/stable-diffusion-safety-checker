import torch
from diffusers.pipelines.stable_diffusion.safety_checker import (
    StableDiffusionSafetyChecker,
)
from transformers import AutoFeatureExtractor

from safety_checker.src.device_utils import get_device

MODEL_NAME = "CompVis/stable-diffusion-safety-checker"

# Reference:
# https://huggingface.co/CompVis/stable-diffusion-safety-checker


def get_safety_checker_processor(
    dtype: torch.dtype = torch.float16,
) -> AutoFeatureExtractor:
    """Load the feature extractor for the safety checker model."""
    return AutoFeatureExtractor.from_pretrained(
        MODEL_NAME,
        device=get_device(),
        dtype=dtype,
    )


def get_safety_checker_model() -> StableDiffusionSafetyChecker:
    """Load the safety checker model and move it to the available device."""
    return StableDiffusionSafetyChecker.from_pretrained(MODEL_NAME).to(get_device())
