from src.cli import build_parser


def test_train_arguments():
    args = build_parser().parse_args(["train", "--train-size", "1000", "--cv-folds", "2"])
    assert args.command == "train"
    assert args.train_size == 1000
    assert args.cv_folds == 2


def test_serve_arguments():
    args = build_parser().parse_args(["serve", "--port", "8010"])
    assert args.command == "serve"
    assert args.port == 8010
