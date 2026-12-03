from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import Tensor, __version__, manual_seed, no_grad
from .benchmark import run_benchmarks
from .dashboard import serve_dashboard
from .data import CIFAR10, MNIST, CharacterDataset, CharacterVocabulary, DataLoader
from .gradcheck import gradcheck
from .metrics import perplexity
from .models import DecoderTransformer, ImageCNN
from .nn import Module, functional
from .optim import SGD, Adam, AdamW, Momentum, Optimizer
from .serialization import Checkpoint, load_checkpoint
from .training import BatchLoader, JSONLLogger, Trainer, evaluate

_OPTIMIZERS = {"sgd": SGD, "momentum": Momentum, "adam": Adam, "adamw": AdamW}
_IMAGE_DATASETS = {"mnist": (MNIST, 1, 28), "cifar10": (CIFAR10, 3, 32)}


def _json(record: Any) -> None:
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def _image_loader(
    dataset: str, root: Path, batch_size: int, *, train: bool, download: bool, limit: int | None, seed: int
) -> BatchLoader:
    dataset_type, _, _ = _IMAGE_DATASETS[dataset]
    data = dataset_type(root / dataset, train=train, download=download, limit=limit)
    return DataLoader(data, batch_size, shuffle=train, seed=seed)


def _text(path: Path | None) -> tuple[str, str]:
    if path is None:
        raise ValueError("Provide a UTF-8 corpus using --text")
    data = path.read_bytes()
    return data.decode("utf-8"), hashlib.sha256(data).hexdigest()


def _fresh_configuration(arguments: argparse.Namespace) -> dict[str, Any]:
    options: dict[str, Any] = {
        "seed": arguments.seed,
        "batch_size": arguments.batch_size,
        "accumulate_steps": arguments.accumulate_steps,
        "clip_gradient": arguments.clip_gradient,
    }
    if arguments.task == "image":
        _, channels, image_size = _IMAGE_DATASETS[arguments.dataset]
        configuration = {
            "channels": channels,
            "image_size": image_size,
            "width": arguments.width,
            "dropout": arguments.dropout,
        }
        data = {
            "dataset": arguments.dataset,
            "train_limit": arguments.train_limit,
            "evaluation_limit": arguments.evaluation_limit,
        }
    else:
        corpus, digest = _text(arguments.text)
        if not 0 < arguments.validation_fraction < 1:
            raise ValueError("Validation fraction must lie in (0, 1)")
        vocabulary = CharacterVocabulary.from_text(corpus)
        configuration = {
            "vocabulary_size": len(vocabulary),
            "context": arguments.context,
            "dimensions": arguments.dimensions,
            "heads": arguments.heads,
            "layers": arguments.layers,
            "expansion": arguments.expansion,
            "dropout": arguments.dropout,
        }
        data = {
            "characters": list(vocabulary.characters),
            "sha256": digest,
            "split": int(len(corpus) * (1 - arguments.validation_fraction)),
            "stride": arguments.context if arguments.stride is None else arguments.stride,
        }
    return {"task": arguments.task, "model": configuration, "data": data, "training": options}


def _model(metadata: dict[str, Any]) -> Module:
    if metadata["task"] == "image":
        return ImageCNN(**metadata["model"])
    if metadata["task"] == "text":
        return DecoderTransformer(**metadata["model"])
    raise ValueError("Checkpoint does not describe a CLI image or text model")


def _training_loaders(
    arguments: argparse.Namespace, configuration: dict[str, Any]
) -> tuple[BatchLoader, BatchLoader]:
    options = configuration["training"]
    data = configuration["data"]
    if configuration["task"] == "image":
        training = _image_loader(
            data["dataset"],
            arguments.data_dir,
            options["batch_size"],
            train=True,
            download=arguments.download,
            limit=data["train_limit"],
            seed=options["seed"],
        )
        validation = _image_loader(
            data["dataset"],
            arguments.data_dir,
            options["batch_size"],
            train=False,
            download=arguments.download,
            limit=data["evaluation_limit"],
            seed=options["seed"],
        )
        return training, validation
    corpus, digest = _text(arguments.text)
    if digest != data["sha256"]:
        raise ValueError("Resume requires the original training corpus")
    tokens = CharacterVocabulary(data["characters"]).encode(corpus)
    context = configuration["model"]["context"]
    split = data["split"]
    training_data = CharacterDataset(tokens[:split], context, stride=data["stride"])
    validation_data = CharacterDataset(tokens[split:], context, stride=data["stride"])
    return (
        DataLoader(training_data, options["batch_size"], shuffle=True, seed=options["seed"]),
        DataLoader(validation_data, options["batch_size"]),
    )


def _optimizer(model: Module, arguments: argparse.Namespace, checkpoint: Checkpoint | None) -> Optimizer:
    if checkpoint is not None:
        if checkpoint.optimizer is None:
            raise ValueError("Resume requires an optimizer checkpoint")
        for optimizer_type in _OPTIMIZERS.values():
            if optimizer_type.__name__ == checkpoint.optimizer["type"]:
                return optimizer_type(model.parameters(), **checkpoint.optimizer["config"])
        raise ValueError("Unsupported checkpoint optimizer")
    configuration = {} if arguments.learning_rate is None else {"lr": arguments.learning_rate}
    return _OPTIMIZERS[arguments.optimizer](model.parameters(), **configuration)


def _train(arguments: argparse.Namespace) -> None:
    run_dir = arguments.run_dir or Path("runs") / arguments.task
    output = run_dir / "checkpoint.npz"
    log = run_dir / "metrics.jsonl"
    checkpoint = load_checkpoint(arguments.resume) if arguments.resume else None
    if checkpoint is None and (output.exists() or log.exists()):
        raise ValueError(f"Run already exists at {run_dir}. Choose another directory or use --resume.")
    metadata = _fresh_configuration(arguments) if checkpoint is None else checkpoint.metadata
    if metadata["task"] != arguments.task:
        raise ValueError("Checkpoint task does not match the command")
    if checkpoint is not None:
        if output.exists() and output.resolve() != arguments.resume.resolve():
            raise ValueError("The destination already has a different checkpoint")
        if log.exists():
            with log.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.endswith("\n") and json.loads(line).get("step", 0) > checkpoint.step:
                        raise ValueError("Run log is ahead of the checkpoint. Choose a new --run-dir.")
    options = metadata["training"]
    manual_seed(options["seed"])
    model = _model(metadata)
    optimizer = _optimizer(model, arguments, checkpoint)
    if checkpoint is not None:
        checkpoint.restore(model, optimizer, restore_random=True)
    training, validation = _training_loaders(arguments, metadata)
    logger = JSONLLogger(log)

    def record(event: Any) -> None:
        logger(event)
        if event["kind"] == "epoch":
            _json(event)

    trainer = Trainer(
        model,
        optimizer,
        clip_gradient=options["clip_gradient"],
        accumulate_steps=options["accumulate_steps"],
        log=record,
        epoch=checkpoint.epoch if checkpoint else 0,
        step=checkpoint.step if checkpoint else 0,
    )
    trainer.fit(training, validation, epochs=arguments.epochs, checkpoint=output, metadata=metadata)


def _evaluate(arguments: argparse.Namespace) -> None:
    checkpoint = load_checkpoint(arguments.checkpoint)
    model = _model(checkpoint.metadata)
    checkpoint.restore(model)
    data = checkpoint.metadata["data"]
    if isinstance(model, ImageCNN):
        loader = _image_loader(
            data["dataset"],
            arguments.data_dir,
            arguments.batch_size,
            train=False,
            download=arguments.download,
            limit=arguments.sample_limit,
            seed=0,
        )
    else:
        corpus, digest = _text(arguments.text)
        if digest == data["sha256"]:
            corpus = corpus[data["split"] :]
        tokens = CharacterVocabulary(data["characters"]).encode(corpus)
        stride = data["stride"]
        if arguments.sample_limit is not None:
            if arguments.sample_limit < 1:
                raise ValueError("Sample limit must be positive")
            tokens = tokens[: model.context + (arguments.sample_limit - 1) * stride + 1]
        dataset = CharacterDataset(tokens, model.context, stride=stride)
        loader = DataLoader(dataset, arguments.batch_size)
    result = asdict(evaluate(model, loader))
    if isinstance(model, DecoderTransformer):
        score = perplexity(result["loss"])
        result["perplexity"] = score if math.isfinite(score) else None
    _json(result)


def _infer(arguments: argparse.Namespace) -> None:
    checkpoint = load_checkpoint(arguments.checkpoint)
    model = _model(checkpoint.metadata)
    checkpoint.restore(model)
    if isinstance(model, DecoderTransformer):
        if arguments.prompt is None or arguments.input is not None:
            raise ValueError("Text inference requires --prompt")
        vocabulary = CharacterVocabulary(checkpoint.metadata["data"]["characters"])
        response = model.generate(
            vocabulary.encode(arguments.prompt),
            arguments.tokens,
            temperature=arguments.temperature,
            top_k=arguments.top_k,
            seed=arguments.seed,
        )
        print(vocabulary.decode(response.tolist()))
        return
    if arguments.input is None or arguments.prompt is not None:
        raise ValueError("Image inference requires --input with a .npy array")
    if arguments.input.suffix.lower() != ".npy":
        raise ValueError("Image inference requires a .npy file")
    data = np.load(arguments.input, allow_pickle=False)
    if not isinstance(data, np.ndarray):
        data.close()
        raise ValueError("Image inference expects a single NumPy array")
    if data.dtype == np.uint8:
        data = data.astype(np.float32) / 255
    elif data.dtype.kind == "f" and np.all((data >= 0) & (data <= 1)):
        data = data.astype(np.float32)
    else:
        raise ValueError("Image arrays must be uint8 or floating point in [0, 1]")
    if data.ndim == 2 and model.input_shape[0] == 1:
        data = data[None, None]
    elif data.ndim == 3:
        data = data[None]
    model.eval()
    with no_grad():
        scores = functional.softmax(model(Tensor(data))).data
    top_k = 3 if arguments.top_k is None else arguments.top_k
    if not 1 <= top_k <= scores.shape[-1]:
        raise ValueError("top_k must be within the number of image classes")
    indices = np.argsort(-scores, axis=-1, kind="stable")[:, :top_k]
    dataset_name = checkpoint.metadata["data"]["dataset"]
    labels = (
        ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
        if dataset_name == "cifar10"
        else tuple(str(index) for index in range(10))
    )
    _json(
        [
            [{"class": int(index), "label": labels[index], "probability": float(row[index])} for index in order]
            for row, order in zip(scores, indices, strict=True)
        ]
    )


def _benchmark(arguments: argparse.Namespace) -> None:
    report = run_benchmarks(arguments.seed, arguments.warmup, arguments.repeats, arguments.threads)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _json(report)


def _gradient_check(arguments: argparse.Namespace) -> None:
    generator = np.random.default_rng(arguments.seed)
    report = gradcheck(
        lambda left, right: (functional.gelu(left @ right) ** 2).mean(),
        generator.normal(size=(3, 4)),
        generator.normal(size=(4, 2)),
    )
    _json(asdict(report))
    if not report.passed:
        raise RuntimeError("Numerical gradient check failed")


def _training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int, default=1, help="additional epochs to train")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--optimizer", choices=_OPTIMIZERS, default="adamw")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accumulate-steps", type=int, default=1)
    parser.add_argument("--clip-gradient", type=float, default=1.0)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="restore saved model, optimizer, and training settings")
    parser.set_defaults(handler=_train)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neutrino", description="Train CPU neural networks with NumPy")
    parser.add_argument("--version", action="version", version=f"Neutrino Engine {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    tasks = commands.add_parser("train", help="train an image or text model").add_subparsers(
        dest="task", required=True
    )
    image = tasks.add_parser("image", help="train an MNIST or CIFAR-10 classifier")
    _training_arguments(image)
    image.add_argument("--dataset", choices=_IMAGE_DATASETS, default="mnist")
    image.add_argument("--data-dir", type=Path, default=Path("data"))
    image.add_argument("--download", action="store_true")
    image.add_argument("--width", type=int, default=16)
    image.add_argument("--train-limit", type=int)
    image.add_argument("--evaluation-limit", type=int)

    text = tasks.add_parser("text", help="train a character-level decoder Transformer")
    _training_arguments(text)
    text.add_argument("--text", type=Path)
    text.add_argument("--context", type=int, default=32)
    text.add_argument("--dimensions", type=int, default=48)
    text.add_argument("--heads", type=int, default=4)
    text.add_argument("--layers", type=int, default=2)
    text.add_argument("--expansion", type=int, default=4)
    text.add_argument("--stride", type=int)
    text.add_argument("--validation-fraction", type=float, default=0.1)

    evaluation = commands.add_parser("evaluate", help="evaluate a saved checkpoint")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--data-dir", type=Path, default=Path("data"))
    evaluation.add_argument("--download", action="store_true")
    evaluation.add_argument("--sample-limit", type=int)
    evaluation.add_argument("--batch-size", type=int, default=32)
    evaluation.add_argument("--text", type=Path)
    evaluation.set_defaults(handler=_evaluate)

    inference = commands.add_parser("infer", help="classify NumPy images or generate text")
    inference.add_argument("checkpoint", type=Path)
    inputs = inference.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--prompt")
    inference.add_argument("--tokens", type=int, default=80)
    inference.add_argument("--temperature", type=float, default=0.8)
    inference.add_argument("--top-k", type=int)
    inference.add_argument("--seed", type=int, default=42)
    inference.set_defaults(handler=_infer)

    dashboard = commands.add_parser("dashboard", help="serve the live training dashboard")
    dashboard.add_argument("log", type=Path)
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.set_defaults(handler=lambda args: serve_dashboard(args.log, args.host, args.port))

    benchmark = commands.add_parser("benchmark", help="compare forward and backward passes against CPU PyTorch")
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--warmup", type=int, default=3)
    benchmark.add_argument("--repeats", type=int, default=10)
    benchmark.add_argument("--threads", type=int, default=1)
    benchmark.add_argument("--output", type=Path)
    benchmark.set_defaults(handler=_benchmark)

    gradient = commands.add_parser("gradcheck", help="compare autograd with central finite differences")
    gradient.add_argument("--seed", type=int, default=42)
    gradient.set_defaults(handler=_gradient_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        arguments.handler(arguments)
    except KeyboardInterrupt:
        return 130
    except (AssertionError, FloatingPointError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"neutrino: {error}", file=sys.stderr)
        return 1
    return 0
