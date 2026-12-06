from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch.utils.data import DataLoader

from safety_checker.src.image_folder import ImageFolder

if TYPE_CHECKING:
    from collections.abc import Callable

# Reference:
# https://github.com/woctezuma/feature-extractor/blob/minimal/src/dataloader_utils.py


def collate_fn(batch: list[Any]) -> list[Any]:
    """Collate function for data loader. Allows images of different sizes."""
    return batch


def get_dataloader(
    data_dir: str,
    transform: Callable | None,
    batch_size: int = 128,
    num_workers: int = 2,
    collate_fn: Callable = collate_fn,
) -> DataLoader:
    """Get a DataLoader for the images in the data_dir."""
    dataset = ImageFolder(data_dir, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )
