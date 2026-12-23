"""Known and unknown digits of one split (protocol sections 2 and 3). NumPy only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.v1_mnist.component.utils.frozen_split import SplitImages


@dataclass(frozen=True)
class ClassSplit:
    """The images of one split: training (known digits), normal (known) and novel (unknown) validation images.

    ``*_y`` are the known digits renumbered 0..K-1 in increasing digit order (what the network learns);
    ``novel_digits`` keeps the original digits of the novel images, for reporting only.
    """

    known: tuple[int, ...]
    unknown: tuple[int, ...]
    train_x: np.ndarray
    train_y: np.ndarray
    normal_x: np.ndarray
    normal_y: np.ndarray
    novel_x: np.ndarray
    novel_digits: np.ndarray
    train_ids: np.ndarray
    normal_ids: np.ndarray
    novel_ids: np.ndarray


def known_digits(unknown: tuple[int, ...], num_classes: int) -> tuple[int, ...]:
    """Every digit that is not unknown, in increasing order."""
    if len(set(unknown)) != len(unknown) or not all(
        0 <= d < num_classes for d in unknown
    ):
        raise ValueError(
            f"Unknown digits must be distinct and inside 0..{num_classes - 1}: {unknown}"
        )
    known = tuple(d for d in range(num_classes) if d not in unknown)
    if len(known) < 2:
        raise ValueError("At least two known digits are needed.")
    return known


def renumber(labels: np.ndarray, known: tuple[int, ...]) -> np.ndarray:
    """Map known digits to 0..K-1 (increasing digit order). Fails on an unknown digit."""
    lookup = np.full(max(known) + 1, -1, dtype=np.int64)
    lookup[list(known)] = np.arange(len(known))
    labels = np.asarray(labels, dtype=np.int64)
    out = lookup[np.clip(labels, 0, len(lookup) - 1)]
    if (labels < 0).any() or (labels > max(known)).any() or (out < 0).any():
        raise ValueError("renumber() got a digit that is not known.")
    return out


def make_split(
    unknown: tuple[int, ...],
    num_classes: int,
    train: SplitImages,
    val: SplitImages,
    known: tuple[int, ...],
) -> ClassSplit:
    """Select the images of one split from the frozen training and validation splits."""
    if (
        len(known) < 2
        or not unknown
        or len(set(known + unknown)) != len(known + unknown)
        or not all(0 <= d < num_classes for d in known + unknown)
    ):
        raise ValueError("Invalid known and unknown class assignment.")
    tr = np.isin(train.labels, known)
    va_known = np.isin(val.labels, known)
    va_unknown = np.isin(val.labels, unknown)
    return ClassSplit(
        known=known,
        unknown=tuple(unknown),
        train_x=train.images[tr],
        train_y=renumber(train.labels[tr], known),
        normal_x=val.images[va_known],
        normal_y=renumber(val.labels[va_known], known),
        novel_x=val.images[va_unknown],
        novel_digits=val.labels[va_unknown].astype(np.int64),
        train_ids=train.sample_ids[tr],
        normal_ids=val.sample_ids[va_known],
        novel_ids=val.sample_ids[va_unknown],
    )


def cells_covering(bmu: np.ndarray, share: float) -> int:
    """Fewest map cells that together hold at least ``share`` of the images (most-populated cells first)."""
    if not 0 < share <= 1 or len(bmu) == 0:
        raise ValueError("share must be in (0, 1] and there must be images.")
    counts = np.sort(np.bincount(np.asarray(bmu, dtype=np.int64)))[::-1]
    return int(np.searchsorted(np.cumsum(counts), share * len(bmu) - 1e-9) + 1)


def select_rows(data: SplitImages, rows: np.ndarray) -> SplitImages:
    """Select images, labels and matching sample IDs."""
    return SplitImages(
        images=data.images[rows],
        labels=data.labels[rows],
        sample_ids=data.sample_ids[rows],
    )


def partition_images(
    data: SplitImages, count: int, rng: np.random.Generator
) -> tuple[SplitImages, ...]:
    """Partition every class into non-overlapping image blocks."""
    if count < 2 or len(np.unique(data.sample_ids)) != len(data.sample_ids):
        raise ValueError("Invalid partition count or duplicate sample IDs.")
    blocks: list[list[np.ndarray]] = [[] for _ in range(count)]
    for label in np.unique(data.labels):
        rows = rng.permutation(np.flatnonzero(data.labels == label))
        if len(rows) < count:
            raise ValueError("Insufficient samples for disjoint partitions.")
        for i, part in enumerate(np.array_split(rows, count)):
            blocks[i].append(part)
    return tuple(select_rows(data, np.concatenate(b)) for b in blocks)


def split_validation(
    data: SplitImages, fraction: float, rng: np.random.Generator
) -> tuple[SplitImages, SplitImages]:
    """Create separate stratified selection and evaluation sets."""
    if not 0 < fraction < 1:
        raise ValueError("Selection fraction must be between zero and one.")
    selection, evaluation = [], []
    for label in np.unique(data.labels):
        rows = rng.permutation(np.flatnonzero(data.labels == label))
        if len(rows) < 2:
            raise ValueError("Insufficient validation samples.")
        n = min(max(int(len(rows) * fraction), 1), len(rows) - 1)
        selection.append(rows[:n])
        evaluation.append(rows[n:])
    return select_rows(data, np.concatenate(selection)), select_rows(
        data, np.concatenate(evaluation)
    )
