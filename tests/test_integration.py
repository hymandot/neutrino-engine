import gzip
import hashlib
import io
import json
import struct
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from neutrino import data as datasets
from neutrino import manual_seed
from neutrino.cli import main
from neutrino.dashboard import create_server, read_events
from neutrino.data import CIFAR10, MNIST, ArrayDataset, CharacterDataset, CharacterVocabulary, DataLoader
from neutrino.models import DecoderTransformer
from neutrino.training import JSONLLogger


def _images(count: int, channels: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    labels = np.arange(count, dtype=np.uint8) % 2
    images = np.zeros((count, channels, size, size), dtype=np.uint8)
    images[labels == 0, :, : size // 2, : size // 2] = 255
    images[labels == 1, :, size // 2 :, size // 2 :] = 255
    return images, labels


def _write_mnist(root: Path) -> None:
    root.mkdir(parents=True)
    for split, count in (("train", 16), ("t10k", 6)):
        images, labels = _images(count, 1, 28)
        with gzip.open(root / f"{split}-images-idx3-ubyte.gz", "wb") as target:
            target.write(struct.pack(">IIII", 2051, count, 28, 28) + images.tobytes())
        with gzip.open(root / f"{split}-labels-idx1-ubyte.gz", "wb") as target:
            target.write(struct.pack(">II", 2049, count) + labels.tobytes())


def _write_cifar(root: Path) -> None:
    root.mkdir(parents=True)
    with tarfile.open(root / "cifar-10-binary.tar.gz", "w:gz") as archive:
        for batch in (
            "data_batch_1",
            "data_batch_2",
            "data_batch_3",
            "data_batch_4",
            "data_batch_5",
            "test_batch",
        ):
            images, labels = _images(4, 3, 32)
            data = np.concatenate((labels[:, None], images.reshape(4, -1)), axis=1).tobytes()
            metadata = tarfile.TarInfo(f"cifar-10-batches-bin/{batch}.bin")
            metadata.size = len(data)
            archive.addfile(metadata, io.BytesIO(data))


def test_dataloader_batches_epoch_seed_collate_and_length() -> None:
    dataset = ArrayDataset(np.arange(11), np.arange(11) * 2)
    loader = DataLoader(dataset, 4, shuffle=True, seed=11)
    batches = list(loader.batches(1))
    assert list(map(lambda batch: len(batch[0]), batches)) == [4, 4, 3]
    order = np.concatenate([first.data for first, _ in batches])
    same = np.concatenate([first.data for first, _ in loader.batches(1)])
    different = np.concatenate([first.data for first, _ in loader.batches(2)])
    np.testing.assert_array_equal(order, same)
    assert not np.array_equal(order, different)
    assert len(DataLoader(dataset, 4, drop_last=True)) == 2


def test_mnist_download_checks_mirror_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = tmp_path / "fixture"
    cache = tmp_path / "cache"
    _write_mnist(fixture)
    files = {path.name: path.read_bytes() for path in fixture.glob("t10k-*")}
    monkeypatch.setattr(
        datasets, "_MNIST_FILES", {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    )
    requests = []

    def open_archive(url: str, *, timeout: int) -> io.BytesIO:
        requests.append(url)
        name = url.rsplit("/", 1)[-1]
        if url.startswith(datasets._MNIST_URLS[0]):
            if "labels" in name:
                raise TimeoutError("test timeout")
            return io.BytesIO(b"invalid archive")
        return io.BytesIO(files[name])

    monkeypatch.setattr(datasets, "urlopen", open_archive)
    assert len(MNIST(cache, train=False, download=True)) == 6
    assert len(requests) == 4
    assert {path.name: path.read_bytes() for path in cache.iterdir()} == files


def test_character_data_and_seeded_generation() -> None:
    vocabulary = CharacterVocabulary.from_text("naïve ☼ café")
    assert vocabulary.decode(vocabulary.encode("☼ café").tolist()) == "☼ café"
    with pytest.raises(ValueError, match="missing"):
        vocabulary.encode("z")
    encoded = vocabulary.encode("naïve ☼ café")
    data = CharacterDataset(encoded, 3, stride=2)
    inputs, targets = data[1]
    np.testing.assert_array_equal(inputs, encoded[2:5])
    np.testing.assert_array_equal(targets, encoded[3:6])
    manual_seed(10)
    model = DecoderTransformer(len(vocabulary), context=3, dimensions=4, heads=2, layers=1)
    prompt = vocabulary.encode("café")
    first = model.generate(prompt, 8, top_k=3, seed=4)
    np.testing.assert_array_equal(first, model.generate(prompt, 8, top_k=3, seed=4))
    np.testing.assert_array_equal(first[: len(prompt)], prompt)
    assert model.training
    assert len(model.generate(prompt, 2, temperature=0)) == 6


@pytest.mark.parametrize("dataset", ["mnist", "cifar10"])
def test_image_cli_trains_evaluates_infers_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dataset: str
) -> None:
    archive_root = tmp_path / "data"
    if dataset == "mnist":
        _write_mnist(archive_root / dataset)
        assert MNIST(archive_root / dataset, limit=5)[0][0].shape == (1, 28, 28)
    else:
        _write_cifar(archive_root / dataset)
        assert len(CIFAR10(archive_root / dataset, train=True, limit=5)) == 5
        assert CIFAR10(archive_root / dataset, train=False)[0][0].shape == (3, 32, 32)
    run = tmp_path / dataset
    command = [
        "train",
        "image",
        "--dataset",
        dataset,
        "--data-dir",
        str(archive_root),
        "--run-dir",
        str(run),
        "--width",
        "2",
        "--batch-size",
        "4",
        "--train-limit",
        "8",
        "--evaluation-limit",
        "4",
    ]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["train"]["items"] == 8
    checkpoint = run / "checkpoint.npz"
    assert main(["evaluate", str(checkpoint), "--data-dir", str(archive_root), "--sample-limit", "4"]) == 0
    evaluation = json.loads(capsys.readouterr().out)
    assert evaluation["items"] == 4 and 0 <= evaluation["accuracy"] <= 1
    image = tmp_path / "image.npy"
    shape = (28, 28) if dataset == "mnist" else (3, 32, 32)
    np.save(image, np.zeros(shape, dtype=np.uint8))
    assert main(["infer", str(checkpoint), "--input", str(image), "--top-k", "2"]) == 0
    response = json.loads(capsys.readouterr().out)
    assert len(response) == 1 and len(response[0]) == 2
    assert response[0][0]["probability"] >= response[0][1]["probability"]
    assert main([*command, "--resume", str(checkpoint)]) == 0
    assert json.loads(capsys.readouterr().out)["epoch"] == 2


def test_text_cli_trains_evaluates_and_generates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / "story.txt"
    corpus.write_text("the small blue bird crossed the river. " * 12, encoding="utf-8")
    run = tmp_path / "run"
    assert (
        main(
            [
                "train",
                "text",
                "--run-dir",
                str(run),
                "--text",
                str(corpus),
                "--context",
                "8",
                "--dimensions",
                "8",
                "--heads",
                "2",
                "--layers",
                "1",
                "--batch-size",
                "8",
                "--epochs",
                "2",
            ]
        )
        == 0
    )
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(events) == 2 and events[-1]["validation"]["loss"] > 0
    checkpoint = run / "checkpoint.npz"
    assert main(["evaluate", str(checkpoint), "--text", str(corpus)]) == 0
    assert json.loads(capsys.readouterr().out)["perplexity"] >= 1
    arguments = ["infer", str(checkpoint), "--prompt", "the ", "--tokens", "10", "--seed", "12"]
    assert main(arguments) == 0
    result = capsys.readouterr().out
    assert result.startswith("the ") and len(result.removesuffix("\n")) == 14
    assert main(arguments) == 0
    assert capsys.readouterr().out == result


def test_dashboard_event_cursor_skips_partial_and_malformed_lines(tmp_path: Path) -> None:
    log = tmp_path / "training.jsonl"
    assert read_events(log, 0)["events"] == []
    logger = JSONLLogger(log)
    logger({"kind": "step", "step": 1})
    current = read_events(log, 0)
    with log.open("ab") as stream:
        stream.write(b'invalid\n{"kind":"step","loss":1e1000}\n{"kind":"epoch","step":')
    partial = read_events(log, current["offset"])
    assert partial["events"] == []
    with log.open("ab") as stream:
        stream.write(b"2}\n")
    assert read_events(log, partial["offset"])["events"] == [{"kind": "epoch", "step": 2}]
    log.write_text("")
    assert read_events(log, partial["offset"])["reset"]


def test_dashboard_serves_static_assets_and_json(tmp_path: Path) -> None:
    log = tmp_path / "training.jsonl"
    JSONLLogger(log)({"kind": "step", "step": 1, "loss": 0.5, "gradient_norm": 0.25})
    with create_server(log, port=0) as server, ThreadPoolExecutor(max_workers=1) as executor:
        thread = executor.submit(server.serve_forever)
        try:
            host = f"http://127.0.0.1:{server.server_port}"
            with urlopen(host, timeout=2) as response:
                assert b"Training dashboard" in response.read()
                assert response.headers["X-Content-Type-Options"] == "nosniff"
            with urlopen(host + "/dashboard.js", timeout=2) as response:
                assert b"Gradient norm" in response.read() or response.headers["Content-Type"].startswith(
                    "text/javascript"
                )
            with urlopen(host + "/api/events?offset=0", timeout=2) as response:
                assert json.load(response)["events"][0]["gradient_norm"] == 0.25
            with pytest.raises(HTTPError, match="400"):
                urlopen(host + "/api/events?offset=-1", timeout=2)
            with pytest.raises(HTTPError, match="404"):
                urlopen(host + "/missing", timeout=2)
        finally:
            server.shutdown()
            thread.result(timeout=2)
