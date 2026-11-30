from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def bank_frame() -> pd.DataFrame:
    rows = []
    for idx in range(240):
        positive = idx % 5 == 0 or (idx >= 130 and idx % 7 == 0)
        rows.append(
            {
                "age": 24 + idx % 45,
                "job": "student" if idx % 5 == 0 else "services",
                "marital": "single" if idx % 3 == 0 else "married",
                "education": "unknown" if idx % 3 == 0 else "university.degree",
                "default": "no",
                "housing": "yes" if idx % 2 == 0 else "no",
                "loan": "no",
                "contact": "telephone",
                "month": "may" if idx < 130 else "aug",
                "day_of_week": "mon",
                "duration": 250 + idx % 80 if positive else 10 + idx % 80,
                "campaign": idx % 4 + 1,
                "pdays": 5 if idx >= 130 and idx % 7 == 0 else 999,
                "previous": int(idx >= 130 and idx % 7 == 0),
                "poutcome": "success" if idx >= 130 and idx % 7 == 0 else "nonexistent",
                "emp.var.rate": -0.3,
                "cons.price.idx": 93.7,
                "cons.conf.idx": -39.4,
                "euribor3m": 4.1 if idx < 130 else 1.2,
                "nr.employed": 5117.5,
                "y": "yes" if positive else "no",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def csv_path(tmp_path: Path, bank_frame: pd.DataFrame) -> Path:
    path = tmp_path / "synthetic-bank.csv"
    bank_frame.to_csv(path, sep=";", index=False)
    return path
