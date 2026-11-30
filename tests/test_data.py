from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from model_reliability_lab import data
from model_reliability_lab.preprocessing import build_preprocessor
from model_reliability_lab.splitting import split_rows


def test_csv_preserves_source_order_and_unknown_category(
    csv_path: Path, bank_frame: pd.DataFrame
) -> None:
    loaded = data.load_data(csv_path)
    assert loaded.index.tolist() == list(range(len(bank_frame)))
    assert loaded["age"].tolist() == bank_frame["age"].tolist()
    assert loaded["education"].tolist() == bank_frame["education"].tolist()
    assert loaded["y"].tolist() == bank_frame["y"].eq("yes").astype(int).tolist()


def test_schema_requires_exact_columns(bank_frame: pd.DataFrame) -> None:
    missing = bank_frame.drop(columns="job")
    with pytest.raises(ValueError, match="missing=.*job"):
        data.validate_data(missing)
    with pytest.raises(ValueError, match="extra=.*timestamp"):
        data.validate_data(bank_frame.assign(timestamp="2008-05-01"))
    with pytest.raises(ValueError, match="empty"):
        data.validate_data(bank_frame.iloc[:0])


@pytest.mark.parametrize(
    ("column", "bad_value", "message"),
    [
        ("duration", -1, "nonnegative"),
        ("age", "abc", "finite"),
        ("euribor3m", np.inf, "finite"),
        ("loan", "", "nonempty"),
        ("y", "maybe", "y must"),
    ],
)
def test_schema_rejects_invalid_cells(
    bank_frame: pd.DataFrame, column: str, bad_value: str | float, message: str
) -> None:
    bank_frame[column] = bank_frame[column].astype(object)
    bank_frame.loc[0, column] = bad_value
    with pytest.raises(ValueError, match=message):
        data.validate_data(bank_frame)


def test_fetch_uses_verified_cache_and_refresh(
    tmp_path: Path, csv_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = csv_path.read_bytes()
    monkeypatch.setattr(data, "SOURCE_SHA256", sha256(raw).hexdigest())

    def network_forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("data acquisition test must run offline")

    monkeypatch.setattr(data, "urlopen", network_forbidden)
    inner = BytesIO()
    with ZipFile(inner, "w") as archive:
        archive.writestr(f"bank-additional/{data.FILENAME}", raw)
    outer = tmp_path / "archive.zip"
    with ZipFile(outer, "w") as archive:
        archive.writestr("bank-additional.zip", inner.getvalue())
    cached = tmp_path / "cache" / data.FILENAME

    assert data.fetch_data(cached, archive=outer) == cached
    assert data.fetch_data(cached) == cached
    cached.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="differs from the official CSV"):
        data.fetch_data(cached)
    assert data.fetch_data(cached, archive=outer, refresh=True).read_bytes() == raw


def test_protocols_cover_rows_once_and_random_is_seeded() -> None:
    n_rows = 101
    temporal = split_rows(n_rows, "chronological", 19)
    random = split_rows(n_rows, "random", 19)
    for parts in (temporal, random):
        assert [len(rows) for _, rows in parts.items()] == [55, 15, 10, 21]
        seen = np.concatenate([rows for _, rows in parts.items()])
        np.testing.assert_array_equal(np.sort(seen), np.arange(n_rows))
    np.testing.assert_array_equal(temporal.test, np.arange(80, 101))
    np.testing.assert_array_equal(random.test, split_rows(n_rows, "random", 19).test)
    assert not np.array_equal(random.test, split_rows(n_rows, "random", 42).test)


def test_preprocessing_allowlist_and_unseen_categories(bank_frame: pd.DataFrame) -> None:
    train = bank_frame.iloc[:130]
    safe = build_preprocessor().fit(train)
    leakage = build_preprocessor(include_duration=True).fit(train)
    present = {column for _, _, columns in safe.transformers_[:-1] for column in columns}
    assert present == set(data.SAFE_NUMERIC + data.SAFE_CATEGORICAL)
    safe_names = set(safe.get_feature_names_out())
    assert set(leakage.get_feature_names_out()) - safe_names == {"numeric__duration"}

    later = bank_frame.iloc[[140]].assign(job="unseen")
    baseline = safe.transform(later)
    modified = later.assign(duration=400, y="yes", contact="cellular", campaign=31, euribor3m=5.0)
    np.testing.assert_array_equal(baseline, safe.transform(modified))
    assert not np.array_equal(leakage.transform(later), leakage.transform(modified))
    names = safe.get_feature_names_out()
    assert baseline[0, np.char.startswith(names.astype(str), "categorical__job_")].sum() == 0
    assert np.isfinite(baseline).all()
    never = safe.transform(later.assign(pdays=999))
    flag = names.tolist().index("no_previous_contact__pdays")
    assert baseline[0, flag] == 0
    assert never[0, flag] == 1
