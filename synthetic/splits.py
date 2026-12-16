"""Leakage-safe dataset splits, assigned by *source*, never by frame.

Every clip derived from the same source (same ``source_id``, i.e.
same canvas/scene) lands in exactly one split, so near-identical
frames from one source can never leak across train/val/test.

Ratios are targets over the number of *sources*. With very few
sources the realised ratios differ (that is unavoidable); with
>= 3 sources each split gets at least one source, and with 1--2
sources everything is train. Assignment is deterministic for a
given seed: sources are sorted, permuted with
``np.random.default_rng(seed)``, then dealt train/val/test.
"""

from __future__ import annotations

import numpy as np

SPLIT_NAMES = ("train", "val", "test")


def _counts(n_sources: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    if n_sources <= 0:
        return (0, 0, 0)
    if n_sources < 3:
        return (n_sources, 0, 0)
    n_test = max(1, round(n_sources * ratios[2]))
    n_val = max(1, round(n_sources * ratios[1]))
    if n_val + n_test >= n_sources:  # keep at least one train source
        n_test = max(1, n_sources - n_val - 1)
    n_train = n_sources - n_val - n_test
    return (n_train, n_val, n_test)


def assign_splits(
    source_ids: list[str] | tuple[str, ...],
    seed: int = 0,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, str]:
    """Map each unique ``source_id`` to 'train' | 'val' | 'test'."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) \
            or not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"ratios must be 3 non-negative values summing to 1, got {ratios}")
    sources = sorted(set(source_ids))
    if not sources:
        return {}
    n_train, n_val, _ = _counts(len(sources), ratios)
    order = np.random.default_rng(seed).permutation(len(sources))
    assignment: dict[str, str] = {}
    for rank, idx in enumerate(order):
        if rank < n_train:
            split = "train"
        elif rank < n_train + n_val:
            split = "val"
        else:
            split = "test"
        assignment[sources[int(idx)]] = split
    return assignment


def split_for_source(assignment: dict[str, str], source_id: str) -> str:
    """Lookup with a clear error (unknown source = would-be leakage)."""
    try:
        return assignment[source_id]
    except KeyError:
        raise KeyError(
            f"source {source_id!r} has no split; assign splits before generation"
        ) from None
