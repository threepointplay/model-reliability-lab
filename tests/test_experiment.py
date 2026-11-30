import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from model_reliability_lab import experiment
from model_reliability_lab.calibration import fit_sigmoid
from model_reliability_lab.cli import main
from model_reliability_lab.metrics import Labels
from model_reliability_lab.splitting import split_rows


def test_pipeline_fitting_and_calibration_use_only_designated_rows(
    csv_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_rows: list[list[int]] = []
    calibration_rows: list[list[int]] = []
    original_fit = Pipeline.fit

    def trace_fit(
        pipeline: Pipeline, features: pd.DataFrame, y: Labels | None, **params: object
    ) -> Pipeline:
        if "model" in pipeline.named_steps:
            model_rows.append(features.index.tolist())
        return original_fit(pipeline, features, y, **params)

    def trace_calibration(
        model: Pipeline, features: pd.DataFrame, y: Labels, seed: int
    ) -> LogisticRegression:
        calibration_rows.append(features.index.tolist())
        return fit_sigmoid(model, features, y, seed)

    monkeypatch.setattr(Pipeline, "fit", trace_fit)
    monkeypatch.setattr(experiment, "fit_sigmoid", trace_calibration)
    experiment.run_experiment(csv_path, seed=42, replicates=3)
    temporal = split_rows(240, "chronological", 42)
    random = split_rows(240, "random", 42)
    assert model_rows == [temporal.train.tolist()] * 6 + [random.train.tolist()] * 5
    assert (
        calibration_rows == [temporal.calibration.tolist()] * 2 + [random.calibration.tolist()] * 2
    )


def test_heldout_label_changes_do_not_change_chronological_choices(
    csv_path: Path, bank_frame: pd.DataFrame
) -> None:
    original = experiment.run_experiment(csv_path, replicates=3)
    held_out = split_rows(len(bank_frame), "chronological", 42).test.tolist()
    labels = bank_frame.loc[held_out, "y"].map({"yes": "no", "no": "yes"})
    bank_frame.loc[held_out, "y"] = labels
    bank_frame.to_csv(csv_path, sep=";", index=False)
    changed = experiment.run_experiment(csv_path, replicates=3)
    for name, model in original["chronological"]["models"].items():
        compared = changed["chronological"]["models"][name]
        assert model["candidates"] == compared["candidates"]
        assert model["selected_parameters"] == compared["selected_parameters"]
        assert model["raw"]["threshold"] == compared["raw"]["threshold"]
        assert model["raw"]["average_precision"] != compared["raw"]["average_precision"]
        before, after = model["calibration"], compared["calibration"]
        if before is not None and after is not None:
            assert before["intercept"] == after["intercept"]
            assert before["slope"] == after["slope"]
            assert before["scores"]["threshold"] == after["scores"]["threshold"]


def test_cli_run_reproduces_metrics_and_report_renders_from_json(
    csv_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "output"
    arguments = [
        "run",
        "--data",
        str(csv_path),
        "--output",
        str(output),
        "--bootstrap-replicates",
        "4",
    ]
    assert main(arguments) == 0
    metrics = output / "metrics.json"
    first = metrics.read_bytes()
    assert main(arguments) == 0
    assert metrics.read_bytes() == first
    result = json.loads(first)
    assert result["dataset"]["rows"] == 240
    assert sum(result["chronological"]["models"]["logistic"]["raw"]["confusion_matrix"][0]) > 0
    assert "duration" in result["chronological"]["models"]
    assert "duration" not in result["random"]["models"]
    assert "scikit-learn" in result["environment"]
    assert [part["partition"]["rows"] for part in result["chronological_slices"]] == [24, 24]

    csv_path.unlink()
    assert main(["report", "--metrics", str(metrics), "--output", str(output)]) == 0
    report = (output / "report.md").read_text(encoding="utf-8")
    for heading in (
        "Chronological holdout",
        "duration and leakage",
        "Calibration",
        "Paired bootstrap",
        "Distribution shift",
    ):
        assert heading in report
    for filename in ("precision-recall.png", "calibration.png", "distribution-shift.png"):
        assert f"]({filename})" in report
        assert (output / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    table_width = None
    for line in report.splitlines():
        if not line.startswith("|"):
            table_width = None
        elif table_width is None:
            table_width = line.count("|")
        else:
            assert line.count("|") == table_width
    assert "report.md" in capsys.readouterr().out


def test_cli_missing_data_explains_acquisition(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["run", "--data", str(tmp_path / "missing.csv")])
    assert error.value.code == 2
    assert "model-lab fetch-data" in capsys.readouterr().err
