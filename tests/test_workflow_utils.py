from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from safety_checker.src import workflow_utils
from safety_checker.src.workflow_utils import apply_workflow

BATCH_SIZE = 2
NUM_CONCEPTS = 2


class FakeDataset:
    def __init__(self, samples):
        self.samples = samples


class FakeLoader:
    def __init__(self, batches, samples):
        self._batches = batches
        self.dataset = FakeDataset(samples)

    def __iter__(self):
        return iter(self._batches)


def fake_processor(imgs):
    return SimpleNamespace(pixel_values=np.zeros((len(imgs), 3, 2, 2)))


def make_patches(detect_results):
    processor = MagicMock(side_effect=fake_processor)
    detect = MagicMock(side_effect=detect_results)
    return (
        patch.object(
            workflow_utils,
            "get_safety_checker_processor",
            return_value=processor,
        ),
        patch.object(workflow_utils, "get_safety_checker_model"),
        patch.object(workflow_utils, "detect_bad_concepts", detect),
        detect,
    )


class TestApplyWorkflow:
    def test_aggregates_results_across_batches(self):
        batches = [["img0", "img1"], ["img2"]]
        samples = ["a.png", "b.png", "c.png"]
        loader = FakeLoader(batches, samples)
        detect_results = [
            ([[0], []], torch.tensor([[0.1, 0.2], [0.3, 0.4]])),
            ([[1]], torch.tensor([[0.5, 0.6]])),
        ]
        patch_processor, patch_model, patch_detect, detect = make_patches(
            detect_results,
        )

        with patch_processor, patch_model, patch_detect:
            aggregate, scores, fnames = apply_workflow(
                loader,
                BATCH_SIZE,
                verbose=False,
            )

        assert aggregate == [[0], [], [1]]
        assert fnames == samples
        expected_scores = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        assert torch.allclose(scores, expected_scores)
        assert detect.call_count == len(batches)

    def test_empty_loader_returns_empty_results(self):
        loader = FakeLoader([], [])
        patch_processor, patch_model, patch_detect, detect = make_patches([])

        with patch_processor, patch_model, patch_detect:
            aggregate, scores, fnames = apply_workflow(
                loader,
                BATCH_SIZE,
                verbose=False,
            )

        assert aggregate == []
        assert fnames == []
        assert scores.numel() == 0
        detect.assert_not_called()

    def test_scores_shape_matches_number_of_concepts(self):
        loader = FakeLoader([["img0", "img1"]], ["a.png", "b.png"])
        detect_results = [
            ([[], []], torch.zeros(BATCH_SIZE, NUM_CONCEPTS)),
        ]
        patch_processor, patch_model, patch_detect, _ = make_patches(detect_results)

        with patch_processor, patch_model, patch_detect:
            _, scores, _ = apply_workflow(loader, BATCH_SIZE, verbose=False)

        assert scores.shape == (BATCH_SIZE, NUM_CONCEPTS)

    def test_verbose_prints_batch_progress(self, capsys):
        loader = FakeLoader([["img0"]], ["a.png"])
        detect_results = [([[0]], torch.zeros(1, NUM_CONCEPTS))]
        patch_processor, patch_model, patch_detect, _ = make_patches(detect_results)

        with patch_processor, patch_model, patch_detect:
            apply_workflow(loader, BATCH_SIZE, verbose=True)

        assert "Extraction of batch" in capsys.readouterr().out
