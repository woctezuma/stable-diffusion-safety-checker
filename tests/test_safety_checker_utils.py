import pytest
import torch
from torch import nn

from safety_checker.src.safety_checker_utils import (
    BASE_ADJUSTMENT,
    SPECIAL_CARE_ADJUSTMENT,
    cosine_distance,
    detect_bad_concepts,
)

CONCEPT_THRESHOLD = 0.5


class FakeVisionModel:
    def __call__(self, clip_input):
        return None, clip_input


class FakeSafetyCheckerModel:
    def __init__(
        self,
        special_care_embeds,
        concept_embeds,
        special_care_weights,
        concept_weights,
    ):
        self.vision_model = FakeVisionModel()
        self.visual_projection = nn.Identity()
        self.special_care_embeds = special_care_embeds
        self.concept_embeds = concept_embeds
        self.special_care_embeds_weights = special_care_weights
        self.concept_embeds_weights = concept_weights


class TestCosineDistance:
    def test_identical_embeddings_have_unit_self_similarity(self):
        embeds = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        dist = cosine_distance(embeds, embeds)
        assert torch.allclose(dist.diagonal(), torch.ones(2))
        assert torch.allclose(dist, dist.t())

    def test_orthogonal_embeddings_have_zero_similarity(self):
        image_embeds = torch.tensor([[1.0, 0.0]])
        text_embeds = torch.tensor([[0.0, 1.0]])
        dist = cosine_distance(image_embeds, text_embeds)
        assert torch.allclose(dist, torch.zeros(1, 1))

    def test_output_shape(self):
        image_embeds = torch.randn(3, 4)
        text_embeds = torch.randn(2, 4)
        assert cosine_distance(image_embeds, text_embeds).shape == (3, 2)


class TestDetectBadConcepts:
    def test_no_concepts_flagged(self):
        clip_input = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        model = FakeSafetyCheckerModel(
            special_care_embeds=torch.tensor([[0.0, 0.0, 1.0]]),
            concept_embeds=torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),
            special_care_weights=torch.tensor([CONCEPT_THRESHOLD]),
            concept_weights=torch.tensor([CONCEPT_THRESHOLD, CONCEPT_THRESHOLD]),
        )

        bad_concepts, scores = detect_bad_concepts(model, clip_input)

        assert bad_concepts == [[], []]
        assert scores.shape == (2, 2)
        expected = -CONCEPT_THRESHOLD + BASE_ADJUSTMENT
        assert torch.allclose(scores, torch.full((2, 2), expected))

    def test_aligned_concepts_are_flagged(self):
        clip_input = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        model = FakeSafetyCheckerModel(
            special_care_embeds=torch.tensor([[0.0, 0.0, 1.0]]),
            concept_embeds=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            special_care_weights=torch.tensor([CONCEPT_THRESHOLD]),
            concept_weights=torch.tensor([CONCEPT_THRESHOLD, CONCEPT_THRESHOLD]),
        )

        bad_concepts, scores = detect_bad_concepts(model, clip_input)

        assert bad_concepts == [[0], [1]]
        expected = torch.tensor(
            [
                [1.0 - CONCEPT_THRESHOLD, -CONCEPT_THRESHOLD],
                [-CONCEPT_THRESHOLD, 1.0 - CONCEPT_THRESHOLD],
            ],
        )
        assert torch.allclose(scores, expected, atol=1e-6)

    def test_special_care_adds_adjustment_to_concept_scores(self):
        clip_input = torch.tensor([[1.0, 0.0, 0.0]])
        model = FakeSafetyCheckerModel(
            special_care_embeds=torch.tensor([[1.0, 0.0, 0.0]]),
            concept_embeds=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            special_care_weights=torch.tensor([CONCEPT_THRESHOLD]),
            concept_weights=torch.tensor([CONCEPT_THRESHOLD, CONCEPT_THRESHOLD]),
        )

        bad_concepts, scores = detect_bad_concepts(model, clip_input)

        assert bad_concepts == [[0]]
        flagged_score = 1.0 - CONCEPT_THRESHOLD + SPECIAL_CARE_ADJUSTMENT
        unflagged_score = -CONCEPT_THRESHOLD + SPECIAL_CARE_ADJUSTMENT
        assert scores[0, 0].item() == pytest.approx(flagged_score, abs=1e-6)
        assert scores[0, 1].item() == pytest.approx(unflagged_score, abs=1e-6)

    def test_zero_special_care_score_does_not_trigger_adjustment(self):
        clip_input = torch.tensor([[1.0, 0.0, 0.0]])
        model = FakeSafetyCheckerModel(
            special_care_embeds=torch.tensor([[1.0, 0.0, 0.0]]),
            concept_embeds=torch.tensor([[1.0, 0.0, 0.0]]),
            special_care_weights=torch.tensor([1.0]),
            concept_weights=torch.tensor([CONCEPT_THRESHOLD]),
        )

        bad_concepts, scores = detect_bad_concepts(model, clip_input)

        assert bad_concepts == [[0]]
        expected = 1.0 - CONCEPT_THRESHOLD + BASE_ADJUSTMENT
        assert scores[0, 0].item() == pytest.approx(expected, abs=1e-6)
