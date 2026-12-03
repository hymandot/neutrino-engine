from __future__ import annotations

import gzip
import hashlib
import struct
import tarfile
from collections.abc import Callable, Iterator, Sequence
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Generic, TypeVar
from urllib.request import urlopen

import numpy as np
from numpy.typing import ArrayLike

from .tensor import Array, Tensor

Sample = TypeVar("Sample")
Batch = TypeVar("Batch")


class Dataset(Generic[Sample]):
    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Sample:
        raise NotImplementedError


class ArrayDataset(Dataset[tuple[Any, ...]]):
    def __init__(self, *arrays: ArrayLike) -> None:
        self.arrays = tuple(np.asarray(array) for array in arrays)
        if not self.arrays or any(array.ndim == 0 or len(array) != len(self.arrays[0]) for array in self.arrays):
            raise ValueError("ArrayDataset requires arrays with the same leading dimension")

    def __len__(self) -> int:
        return len(self.arrays[0])

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        return tuple(array[index] for array in self.arrays)


def default_collate(samples: Sequence[Any]) -> Any:
    first = samples[0]
    if isinstance(first, dict):
        if any(sample.keys() != first.keys() for sample in samples):
            raise ValueError("Mapping samples must have matching keys")
        return {name: default_collate([sample[name] for sample in samples]) for name in first}
    if isinstance(first, tuple):
        return tuple(default_collate(items) for items in zip(*samples, strict=True))
    return Tensor(np.stack([sample.data if isinstance(sample, Tensor) else sample for sample in samples]))


class DataLoader(Generic[Sample, Batch]):
    def __init__(
        self,
        dataset: Dataset[Sample],
        batch_size: int = 32,
        *,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 0,
        collate: Callable[[Sequence[Sample]], Batch] = default_collate,
    ) -> None:
        if batch_size < 1 or seed < 0:
            raise ValueError("Batch size must be positive and seed nonnegative")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.collate = collate

    def __len__(self) -> int:
        count, remainder = divmod(len(self.dataset), self.batch_size)
        return count + int(bool(remainder) and not self.drop_last)

    def __iter__(self) -> Iterator[Batch]:
        return self.batches(0)

    def batches(self, epoch: int) -> Iterator[Batch]:
        if epoch < 0:
            raise ValueError("Epoch must be nonnegative")
        indices = np.arange(len(self.dataset))
        if self.shuffle:
            np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start : start + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                break
            yield self.collate([self.dataset[int(index)] for index in batch])


_MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
_MNIST_URLS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)
_CIFAR_URLS = (
    "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
    "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-binary.tar.gz",
)
_CIFAR_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"


def _dataset_file(path: Path, urls: tuple[str, ...], checksum: str, download: bool) -> Path:
    if path.is_file():
        return path
    if not download:
        raise FileNotFoundError(f"Missing {path}. Enable download or place the official archive at that path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    for url in urls:
        temporary: Path | None = None
        try:
            digest = hashlib.sha256()
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                with urlopen(url, timeout=60) as source:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        stream.write(chunk)
            if digest.hexdigest() != checksum:
                raise ValueError("SHA-256 checksum mismatch")
            temporary.replace(path)
            return path
        except (HTTPException, OSError, ValueError) as error:
            failures.append(f"{url} ({error})")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise OSError(f"Could not download {path.name} from any source. {' | '.join(failures)}")


def _read_idx(path: Path, dimensions: int) -> Array:
    with gzip.open(path, "rb") as stream:
        header_size = 4 * (dimensions + 1)
        header = stream.read(header_size)
        if len(header) != header_size:
            raise ValueError(f"Truncated IDX header in {path}")
        magic, *shape = struct.unpack(f">{dimensions + 1}I", header)
        if magic != 2048 + dimensions or not all(shape):
            raise ValueError(f"Invalid IDX header in {path}")
        data = np.frombuffer(stream.read(), dtype=np.uint8)
        if data.size != int(np.prod(shape, dtype=object)):
            raise ValueError(f"IDX payload size does not match dimensions in {path}")
        return data.reshape(shape)


class ImageDataset(Dataset[tuple[Array, np.int64]]):
    def __init__(self, images: Array, labels: Array, limit: int | None) -> None:
        if images.ndim != 4 or labels.shape != (len(images),) or np.any(labels >= 10):
            raise ValueError("Invalid image or label dimensions or label values")
        if limit is not None and limit < 1:
            raise ValueError("Dataset limit must be positive")
        self.images = images[:limit]
        self.labels = labels[:limit]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Array, np.int64]:
        return self.images[index].astype(np.float32) / 255, np.int64(self.labels[index])


class MNIST(ImageDataset):
    def __init__(
        self, root: str | Path, *, train: bool = True, download: bool = False, limit: int | None = None
    ) -> None:
        root = Path(root)
        prefix = "train" if train else "t10k"
        images_name = f"{prefix}-images-idx3-ubyte.gz"
        labels_name = f"{prefix}-labels-idx1-ubyte.gz"
        images_path, labels_path = (
            _dataset_file(root / name, tuple(url + name for url in _MNIST_URLS), _MNIST_FILES[name], download)
            for name in (images_name, labels_name)
        )
        images = _read_idx(images_path, 3)
        labels = _read_idx(labels_path, 1)
        if images.shape[1:] != (28, 28):
            raise ValueError("Expected 28 by 28 MNIST images")
        super().__init__(images[:, None], labels, limit)


class CIFAR10(ImageDataset):
    def __init__(
        self, root: str | Path, *, train: bool = True, download: bool = False, limit: int | None = None
    ) -> None:
        if limit is not None and limit < 1:
            raise ValueError("Dataset limit must be positive")
        filename = "cifar-10-binary.tar.gz"
        archive_path = _dataset_file(Path(root) / filename, _CIFAR_URLS, _CIFAR_SHA256, download)
        members = tuple(f"data_batch_{index}.bin" for index in range(1, 6)) if train else ("test_batch.bin",)
        records = []
        count = 0
        try:
            with tarfile.open(archive_path, "r:gz") as archive:
                for filename in members:
                    path = f"cifar-10-batches-bin/{filename}"
                    member = archive.getmember(path)
                    record_size = 1 + 3 * 32 * 32
                    available, trailing = divmod(member.size, record_size)
                    if not member.isfile() or not available or trailing:
                        raise ValueError(f"Invalid CIFAR-10 batch {filename}")
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ValueError(f"Could not read CIFAR-10 batch {filename}")
                    to_read = available if limit is None else min(available, limit - count)
                    with stream:
                        records.append(
                            np.frombuffer(stream.read(to_read * record_size), dtype=np.uint8).reshape(
                                -1, record_size
                            )
                        )
                    count += to_read
                    if limit is not None and count >= limit:
                        break
        except (tarfile.TarError, KeyError, EOFError) as error:
            raise ValueError(f"Could not read CIFAR-10 archive {archive_path}: {error}") from error
        data = np.concatenate(records)
        super().__init__(data[:, 1:].reshape(-1, 3, 32, 32), data[:, 0], limit)


class CharacterVocabulary:
    def __init__(self, characters: Sequence[str]) -> None:
        self.characters = tuple(characters)
        if (
            not self.characters
            or len(set(self.characters)) != len(self.characters)
            or any(not isinstance(character, str) or len(character) != 1 for character in self.characters)
        ):
            raise ValueError("Vocabulary requires unique single characters")
        self.indices = {character: index for index, character in enumerate(self.characters)}

    @classmethod
    def from_text(cls, text: str) -> CharacterVocabulary:
        return cls(sorted(set(text)))

    def __len__(self) -> int:
        return len(self.characters)

    def encode(self, text: str) -> Array:
        try:
            return np.asarray([self.indices[character] for character in text], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"Character {error.args[0]!r} is missing from the vocabulary") from error

    def decode(self, indices: Sequence[int]) -> str:
        if any(index < 0 or index >= len(self) for index in indices):
            raise ValueError("Token index out of range")
        return "".join(self.characters[index] for index in indices)


class CharacterDataset(Dataset[tuple[Array, Array]]):
    def __init__(self, tokens: ArrayLike, context: int, *, stride: int = 1) -> None:
        self.tokens = np.asarray(tokens)
        if self.tokens.ndim != 1 or self.tokens.dtype.kind not in "iu":
            raise ValueError("Text tokens must be a one-dimensional integer sequence")
        if min(context, stride) < 1 or len(self.tokens) <= context:
            raise ValueError("Text requires positive context and stride and at least context + 1 tokens")
        self.context = context
        self.stride = stride

    def __len__(self) -> int:
        return 1 + (len(self.tokens) - self.context - 1) // self.stride

    def __getitem__(self, index: int) -> tuple[Array, Array]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.stride
        end = start + self.context
        return self.tokens[start:end], self.tokens[start + 1 : end + 1]
