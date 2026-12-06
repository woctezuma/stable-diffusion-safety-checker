from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm.auto import tqdm

from safety_checker.src.device_utils import get_device
from safety_checker.src.safety_checker_model import (
    get_safety_checker_model,
    get_safety_checker_processor,
)
from safety_checker.src.safety_checker_utils import detect_bad_concepts

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

# Reference:
# https://github.com/woctezuma/feature-extractor/blob/minimal/src/feature_utils.py


def apply_workflow(
    img_loader: DataLoader,
    batch_size: int,
    *,
    verbose: bool = True,
) -> tuple[list[list[int]], torch.Tensor, list[str]]:
    """Run the safety checker over all images in the dataloader."""
    device = get_device()
    processor = get_safety_checker_processor()
    safety_checker_model = get_safety_checker_model()

    aggregate: list[list[int]] = []
    scores: list[torch.Tensor] = []
    sample_fnames: list[str] = []

    with torch.no_grad():
        for ii, imgs in enumerate(tqdm(img_loader)):
            if verbose:
                print(f"\nExtraction of batch n°{ii}.\n")
            clip_input = torch.tensor(np.array(processor(imgs).pixel_values)).to(device)
            bad_concepts, bad_concepts_scores = detect_bad_concepts(
                safety_checker_model,
                clip_input,
            )

            aggregate += bad_concepts
            scores.append(bad_concepts_scores)
            sample_fnames += [
                img_loader.dataset.samples[ii * batch_size + jj]
                for jj in range(len(bad_concepts))
            ]

    scores_tensor = torch.concat(scores, dim=0) if scores else torch.empty(0)

    return aggregate, scores_tensor, sample_fnames
