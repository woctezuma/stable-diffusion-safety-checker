from __future__ import annotations

from typing import TYPE_CHECKING

from torchvision import transforms

if TYPE_CHECKING:
    from torchvision.transforms import InterpolationMode

# Reference:
# https://github.com/woctezuma/feature-extractor/blob/minimal/src/transform_utils.py


def get_target_image_size(
    resize_size: int = 256,
    *,
    keep_ratio: bool = True,
) -> int | tuple[int, int]:
    """Return the target size for resizing, either a scalar or a (h, w) tuple."""
    return resize_size if keep_ratio else (resize_size, resize_size)


def get_transform(
    resize_size: int = 256,
    *,
    keep_ratio: bool = True,
    interpolation: InterpolationMode = transforms.InterpolationMode.BICUBIC,
) -> transforms.Compose:
    """Build a composed transform: resize then convert to tensor."""
    transforms_list = [
        transforms.Resize(
            get_target_image_size(resize_size, keep_ratio=keep_ratio),
            interpolation=interpolation,
        ),
        transforms.ToTensor(),
    ]
    return transforms.Compose(transforms_list)
