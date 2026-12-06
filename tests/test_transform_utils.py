from torchvision import transforms

from safety_checker.src.transform_utils import get_target_image_size, get_transform

SIZE = 256
SMALL_SIZE = 128
NUM_TRANSFORMS = 2


class TestGetTargetImageSize:
    def test_keep_ratio_returns_scalar(self):
        assert get_target_image_size(SIZE, keep_ratio=True) == SIZE

    def test_no_keep_ratio_returns_tuple(self):
        assert get_target_image_size(SIZE, keep_ratio=False) == (SIZE, SIZE)

    def test_default_is_keep_ratio(self):
        assert get_target_image_size(SMALL_SIZE) == SMALL_SIZE


class TestGetTransform:
    def test_returns_compose(self):
        t = get_transform(SIZE, keep_ratio=True)
        assert isinstance(t, transforms.Compose)

    def test_compose_has_two_steps(self):
        t = get_transform(SIZE, keep_ratio=False)
        assert len(t.transforms) == NUM_TRANSFORMS
        assert isinstance(t.transforms[0], transforms.Resize)
        assert isinstance(t.transforms[1], transforms.ToTensor)

    def test_resize_size_applied(self):
        t = get_transform(SMALL_SIZE, keep_ratio=False)
        assert t.transforms[0].size == (SMALL_SIZE, SMALL_SIZE)
