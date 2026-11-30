"""Create disjoint partitions of source row positions."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

PARTITION_PERCENTAGES = (55, 15, 10, 20)
PARTITION_NAMES = ("train", "calibration", "validation", "test")
RowIndices = NDArray[np.int64]
SplitMethod = Literal["chronological", "random"]


@dataclass(frozen=True)
class Partitions:
    train: RowIndices
    calibration: RowIndices
    validation: RowIndices
    test: RowIndices

    def items(self) -> tuple[tuple[str, RowIndices], ...]:
        return tuple(
            zip(
                PARTITION_NAMES,
                (self.train, self.calibration, self.validation, self.test),
                strict=True,
            )
        )


def split_rows(n_rows: int, method: SplitMethod, seed: int) -> Partitions:
    if n_rows < 10:
        raise ValueError("At least 10 rows are required to create four partitions")
    rows = np.arange(n_rows, dtype=np.int64)
    if method == "random":
        np.random.default_rng(seed).shuffle(rows)
    elif method != "chronological":
        raise ValueError(f"Unknown split method {method!r}")

    # Integer arithmetic fixes the boundaries even when the percentages are not exact.
    boundaries = np.cumsum(PARTITION_PERCENTAGES[:-1]) * n_rows // 100
    train, calibration, validation, test = np.split(rows, boundaries)
    return Partitions(*(np.sort(chunk) for chunk in (train, calibration, validation, test)))
