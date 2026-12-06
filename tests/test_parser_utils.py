from safety_checker.src.parser_utils import get_parser

DEFAULT_BATCH_SIZE = 8
DEFAULT_RESIZE_SIZE = 256
CUSTOM_BATCH_SIZE = 4
CUSTOM_RESIZE_SIZE = 512


class TestGetParser:
    def test_defaults(self):
        parser = get_parser()
        args = parser.parse_args([])
        assert args.data_dir == "img"
        assert args.batch_size == DEFAULT_BATCH_SIZE
        assert args.resize_size == DEFAULT_RESIZE_SIZE
        assert args.keep_ratio is False
        assert args.output == "bad_concepts.json"
        assert args.output_scores == "bad_concepts_scores.pth"
        assert args.img_list == "img_list.json"
        assert args.verbose is False
        assert args.summary is False
        assert args.checkpoint is None

    def test_custom_args(self):
        parser = get_parser()
        args = parser.parse_args(
            [
                "--input",
                "my_folder",
                "--batch",
                "4",
                "--resize",
                "512",
                "--keep-ratio",
                "--verbose",
                "--summary",
            ],
        )
        assert args.data_dir == "my_folder"
        assert args.batch_size == CUSTOM_BATCH_SIZE
        assert args.resize_size == CUSTOM_RESIZE_SIZE
        assert args.keep_ratio is True
        assert args.verbose is True
        assert args.summary is True
