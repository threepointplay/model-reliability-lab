"""Acquire and validate the ordered UCI Bank Marketing file."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SOURCE = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
ARCHIVE = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
FILENAME = "bank-additional-full.csv"
SOURCE_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
DEFAULT_DATA = Path("data") / FILENAME

SAFE_NUMERIC = ("age", "pdays", "previous")
SAFE_CATEGORICAL = ("job", "marital", "education", "default", "housing", "loan", "poutcome")
SCHEDULE = ("contact", "month", "day_of_week", "campaign")
ECONOMIC = ("emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed")
COUNT_COLUMNS = (*SAFE_NUMERIC, "duration", "campaign")
NUMERIC_COLUMNS = (*COUNT_COLUMNS, *ECONOMIC)
CATEGORICAL_COLUMNS = (*SAFE_CATEGORICAL, *SCHEDULE[:3])
TARGET = "y"


def validate_data(frame: pd.DataFrame) -> None:
    expected = set((*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS, TARGET))
    if frame.empty or frame.columns.has_duplicates or set(frame.columns) != expected:
        missing = sorted(expected - set(frame.columns))
        extra = sorted(set(frame.columns) - expected)
        raise ValueError(
            f"Invalid Bank Marketing schema or empty file (missing={missing}, extra={extra})"
        )

    for name in NUMERIC_COLUMNS:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain finite numeric values")
        if name in COUNT_COLUMNS and (np.any(values < 0) or np.any(values % 1 != 0)):
            raise ValueError(f"{name} must contain nonnegative integers")
    for name in CATEGORICAL_COLUMNS:
        if not frame[name].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{name} must contain nonempty categories")
    if set(frame[TARGET]) != {"yes", "no"}:
        raise ValueError("y must contain both 'yes' and 'no', with no other values")


def load_data(source: Path | BytesIO) -> pd.DataFrame:
    """Read records in file order and encode the subscription target as 0/1."""
    # Preserve explicit UCI placeholders such as `unknown` as observed categories.
    frame = pd.read_csv(source, sep=";", keep_default_na=False)
    validate_data(frame)
    for name in NUMERIC_COLUMNS:
        frame[name] = pd.to_numeric(frame[name])
    frame[TARGET] = frame[TARGET].eq("yes").astype("int8")
    return frame


def fetch_data(path: Path, *, archive: Path | None = None, refresh: bool = False) -> Path:
    """Cache the verified official CSV, optionally reading a downloaded UCI archive."""
    if path.exists() and not refresh:
        if sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
            raise ValueError(
                f"Cached file {path} differs from the official CSV. Use --refresh to replace it."
            )
        return path

    if archive is None:
        with urlopen(ARCHIVE, timeout=30) as response:
            bundle = response.read()
    else:
        bundle = archive.read_bytes()
    with (
        ZipFile(BytesIO(bundle)) as outer,
        ZipFile(BytesIO(outer.read("bank-additional.zip"))) as inner,
    ):
        raw = inner.read(f"bank-additional/{FILENAME}")
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The extracted CSV does not match the expected UCI SHA-256")

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        temporary.write(raw)
        temporary.close()
        Path(temporary.name).replace(path)
    return path
