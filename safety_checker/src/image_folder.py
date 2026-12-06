from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageFile
from torchvision.datasets.folder import default_loader, is_image_file

if TYPE_CHECKING:
    from collections.abc import Callable

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Reference:
# https://github.com/woctezuma/feature-extractor/blob/minimal/src/image_folder.py


@functools.lru_cache
def get_image_paths(path: str | Path) -> list[str]:
    """Recursively collect all image file paths under the given directory."""
    message = f"Resolving files in: {path}"
    logger = logging.getLogger(__name__)
    logger.info(message)
    paths = []
    for _dirpath, _dirnames, filenames in os.walk(path):
        paths.extend([str(Path(_dirpath) / filename) for filename in filenames])
    return sorted([fn for fn in paths if is_image_file(fn)])


class ImageFolder:
    """An image folder dataset without classes."""

    def __init__(
        self,
        path: str | Path,
        transform: Callable | None = None,
        loader: Callable = default_loader,
    ) -> None:
        self.samples = get_image_paths(path)
        if not self.samples:
            msg = f"No images found in: {path}"
            raise ValueError(msg)
        self.loader = loader
        self.transform = transform

    def __getitem__(self, idx: int) -> Image.Image:
        assert 0 <= idx < len(self)
        img = self.loader(self.samples[idx])
        if self.transform:
            return self.transform(img)
        return img

    def __len__(self) -> int:
        return len(self.samples)
