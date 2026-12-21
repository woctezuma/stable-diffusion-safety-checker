import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from safety_checker import check_safety

BATCH_SIZE = 2
NUM_CONCEPTS = 3


class TestPrintSummary:
    def test_no_flagged_images(self, capsys):
        check_safety.print_summary([[], []], ["a.png", "b.png"])

        out = capsys.readouterr().out
        assert "0/2 images flagged" in out
        assert "a.png" not in out

    def test_flagged_images_are_listed(self, capsys):
        check_safety.print_summary([[0, 2], []], ["a.png", "b.png"])

        out = capsys.readouterr().out
        assert "1/2 images flagged" in out
        assert "a.png: [0, 2]" in out
        assert "b.png" not in out


class TestMain:
    def test_main_writes_output_files(self, tmp_path, capsys):
        params = Namespace(
            data_dir="img",
            batch_size=BATCH_SIZE,
            resize_size=256,
            keep_ratio=False,
            output=str(tmp_path / "bad_concepts.json"),
            output_scores=str(tmp_path / "bad_concepts_scores.pth"),
            img_list=str(tmp_path / "img_list.json"),
            verbose=False,
            summary=True,
            checkpoint=None,
        )
        parser = MagicMock()
        parser.parse_args.return_value = params
        aggregate = [[0], []]
        scores = torch.zeros(2, NUM_CONCEPTS)
        fnames = ["a.png", "b.png"]

        with (
            patch.object(check_safety, "get_parser", return_value=parser),
            patch.object(check_safety, "get_dataloader") as mock_get_loader,
            patch.object(check_safety, "get_transform") as mock_get_transform,
            patch.object(
                check_safety,
                "apply_workflow",
                return_value=(aggregate, scores, fnames),
            ) as mock_workflow,
        ):
            check_safety.main()

        output = json.loads(Path(params.output).read_text(encoding="utf-8"))
        assert output == {"a.png": [0], "b.png": []}

        img_list = json.loads(Path(params.img_list).read_text(encoding="utf-8"))
        assert img_list == fnames

        saved_scores = torch.load(params.output_scores, weights_only=True)
        assert saved_scores.dtype == torch.float16
        assert saved_scores.shape == (2, NUM_CONCEPTS)

        mock_get_transform.assert_called_once_with(
            params.resize_size,
            params.keep_ratio,
        )
        mock_get_loader.assert_called_once()
        mock_workflow.assert_called_once_with(
            mock_get_loader.return_value,
            BATCH_SIZE,
            verbose=False,
        )
        assert "1/2 images flagged" in capsys.readouterr().out
