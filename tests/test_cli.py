from __future__ import annotations

from lanedet.cli import build_parser


def test_cli_parses_classical_command():
    args = build_parser().parse_args(["evaluate-classical", "--limit", "5", "--split", "test"])
    assert args.limit == 5
    assert args.split == "test"
    assert args.func.__name__ == "command_evaluate_classical"


def test_cli_parses_train_command():
    args = build_parser().parse_args(["train-unet", "--epochs", "2", "--batch-size", "4"])
    assert args.epochs == 2
    assert args.batch_size == 4


def test_cli_requires_command():
    try:
        build_parser().parse_args([])
    except SystemExit as exc:
        assert exc.code != 0
    else:  # pragma: no cover
        raise AssertionError("argparse should have exited")
