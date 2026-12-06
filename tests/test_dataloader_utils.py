from PIL import Image

from safety_checker.src.dataloader_utils import collate_fn, get_dataloader
from safety_checker.src.transform_utils import get_transform


def test_collate_fn_returns_batch_unchanged():
    batch = [1, 2, 3]
    assert collate_fn(batch) is batch


def test_get_dataloader(tmp_path):
    Image.new("RGB", (10, 10)).save(tmp_path / "img.png")
    loader = get_dataloader(
        str(tmp_path),
        get_transform(64, keep_ratio=False),
        batch_size=1,
        num_workers=0,
    )
    batch = next(iter(loader))
    assert len(batch) == 1
