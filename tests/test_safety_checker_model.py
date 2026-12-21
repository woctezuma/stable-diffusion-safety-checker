from unittest.mock import patch

import torch

from safety_checker.src import safety_checker_model
from safety_checker.src.device_utils import get_device
from safety_checker.src.safety_checker_model import (
    MODEL_NAME,
    get_safety_checker_model,
    get_safety_checker_processor,
)


class TestGetSafetyCheckerProcessor:
    def test_loads_feature_extractor_from_model_name(self):
        with patch.object(
            safety_checker_model.AutoFeatureExtractor,
            "from_pretrained",
        ) as mock_from_pretrained:
            processor = get_safety_checker_processor()

        mock_from_pretrained.assert_called_once()
        assert mock_from_pretrained.call_args.args == (MODEL_NAME,)
        assert processor is mock_from_pretrained.return_value

    def test_default_dtype_is_float16(self):
        with patch.object(
            safety_checker_model.AutoFeatureExtractor,
            "from_pretrained",
        ) as mock_from_pretrained:
            get_safety_checker_processor()

        assert mock_from_pretrained.call_args.kwargs["dtype"] == torch.float16

    def test_custom_dtype_and_device_are_passed(self):
        with patch.object(
            safety_checker_model.AutoFeatureExtractor,
            "from_pretrained",
        ) as mock_from_pretrained:
            get_safety_checker_processor(dtype=torch.float32)

        assert mock_from_pretrained.call_args.kwargs["dtype"] == torch.float32
        assert mock_from_pretrained.call_args.kwargs["device"] == get_device()


class TestGetSafetyCheckerModel:
    def test_loads_model_and_moves_it_to_device(self):
        with patch.object(
            safety_checker_model.StableDiffusionSafetyChecker,
            "from_pretrained",
        ) as mock_from_pretrained:
            model = get_safety_checker_model()

        mock_from_pretrained.assert_called_once_with(MODEL_NAME)
        mock_from_pretrained.return_value.to.assert_called_once_with(get_device())
        assert model is mock_from_pretrained.return_value.to.return_value
