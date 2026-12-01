"""Verified Fashion-MNIST archives and index-based batches."""

import gzip
import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets.utils import check_integrity, download_url

FASHION_SOURCE = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
)
FASHION_TRAIN = (
    ("train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
    ("train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe"),
)
FASHION_TEST = (
    ("t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79"),
    ("t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310"),
)


@dataclass(frozen=True)
class Examples:
    images: torch.Tensor
    labels: torch.Tensor
    identity: str

    def batch(self, indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[indices].to(torch.float32).div_(255).unsqueeze(1), self.labels[indices]


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_idx(path: Path, dimensions: tuple[int, ...]) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        header = handle.read(4 * (len(dimensions) + 1))
        expected = struct.pack(f">{len(dimensions) + 1}I", 0x800 + len(dimensions), *dimensions)
        if header != expected:
            raise ValueError(f"Unexpected IDX header in {path}")
        payload = handle.read(int(np.prod(dimensions)) + 1)
    if len(payload) != np.prod(dimensions):
        raise ValueError(f"Unexpected IDX payload length in {path}")
    return np.frombuffer(payload, dtype=np.uint8).copy().reshape(dimensions)


def load_fashion_training(root: Path, *, download: bool = False) -> Examples:
    """Load only the official training split; official test files are never opened here."""
    return _load_fashion_split(root, FASHION_TRAIN, "train", 6_000, download)


def load_fashion_test(root: Path) -> Examples:
    """Read the separate official test archives for a future frozen evaluation."""
    return _load_fashion_split(root, FASHION_TEST, "test", 1_000, False)


def _load_fashion_split(
    root: Path,
    archives: tuple[tuple[str, str], ...],
    split: str,
    per_class: int,
    download: bool,
) -> Examples:
    paths = []
    for filename, checksum in archives:
        path = root / filename
        if download:
            download_url(f"{FASHION_SOURCE}/{filename}", str(root), md5=checksum)
        if not check_integrity(str(path), checksum):
            raise ValueError(f"Missing or invalid official Fashion-MNIST archive: {path}")
        paths.append(path)
    images = _read_idx(paths[0], (per_class * 10, 28, 28))
    labels = _read_idx(paths[1], (per_class * 10,))
    if tuple(np.bincount(labels)) != (per_class,) * 10:
        raise ValueError(f"Unexpected Fashion-MNIST {split} label counts")
    identity = f"fashion-mnist/{split}:" + ":".join(map(sha256_file, paths))
    return Examples(torch.from_numpy(images), torch.from_numpy(labels).long(), identity)
