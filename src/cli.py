"""Command line interface for the topic pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="news-topic", description="20 Newsgroups topic pipeline")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and evaluate the classifier")
    train.add_argument("--train-size", type=int, default=6_000)
    train.add_argument("--test-size", type=int, default=2_000)
    train.add_argument("--cv-folds", type=int, default=3)
    train.add_argument("--no-terms", action="store_true")
    serve = commands.add_parser("serve", help="Start the prediction API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    predict = commands.add_parser("predict", help="Predict from a JSON file")
    predict.add_argument("--input", required=True)
    commands.add_parser("info", help="Show model metadata")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        from .train import train_pipeline

        train_pipeline(
            train_sample_size=args.train_size,
            test_sample_size=args.test_size,
            cv_folds=args.cv_folds,
            run_importance=not args.no_terms,
        )
        return 0
    if args.command == "serve":
        import uvicorn

        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=False)
        return 0
    if args.command == "info":
        from .predict import ModelNotFoundError, load_predictor

        try:
            print(json.dumps(load_predictor().info(), indent=2))
        except ModelNotFoundError as error:
            print(str(error), file=sys.stderr)
            return 1
        return 0
    if args.command == "predict":
        from .predict import load_predictor

        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "texts" in payload:
            texts = payload["texts"]
        elif isinstance(payload, dict) and "text" in payload:
            texts = [payload["text"]]
        else:
            texts = payload
        print(json.dumps(load_predictor().predict(texts), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
