import pytest
from PIL import Image
from torchvision import transforms

from safety_checker.src.image_folder import ImageFolder, get_image_paths

EXPECTED_IMAGE_COUNT = 3


@pytest.fixture
def image_dir(tmp_path):
    for name in ["a.png", "b.jpg", "c.txt"]:
        p = tmp_path / name
        if name.endswith((".png", ".jpg")):
            Image.new("RGB", (10, 10)).save(p)
        else:
            p.write_text("not an image")
    sub = tmp_path / "sub"
    sub.mkdir()
    Image.new("RGB", (10, 10)).save(sub / "d.png")
    return tmp_path


class TestGetImagePaths:
    def test_finds_images_recursively(self, image_dir):
        paths = get_image_paths(str(image_dir))
        assert len(paths) == EXPECTED_IMAGE_COUNT
        assert all(p.endswith((".png", ".jpg")) for p in paths)

    def test_ignores_non_images(self, image_dir):
        paths = get_image_paths(str(image_dir))
        assert not any(p.endswith(".txt") for p in paths)

    def test_sorted_output(self, image_dir):
        paths = get_image_paths(str(image_dir))
        assert paths == sorted(paths)


class TestImageFolder:
    def test_len(self, image_dir):
        ds = ImageFolder(str(image_dir))
        assert len(ds) == EXPECTED_IMAGE_COUNT

    def test_getitem_returns_image(self, image_dir):
        ds = ImageFolder(str(image_dir))
        img = ds[0]
        assert isinstance(img, Image.Image)

    def test_getitem_with_transform(self, image_dir):
        ds = ImageFolder(str(image_dir), transform=transforms.ToTensor())
        img = ds[0]
        assert hasattr(img, "shape")

    def test_empty_dir_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No images found"):
            ImageFolder(str(tmp_path))

    def test_nonexistent_dir_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No images found"):
            ImageFolder(str(tmp_path / "does_not_exist"))
