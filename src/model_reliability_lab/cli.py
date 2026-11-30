"""Fetch data, run experiments, and render the report."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from model_reliability_lab.data import DEFAULT_DATA, fetch_data
from model_reliability_lab.experiment import DEFAULT_REPLICATES, DEFAULT_SEED, run_experiment

DEFAULT_OUTPUT = Path("artifacts")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="model-lab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch-data", help="Cache the verified UCI CSV")
    fetch.add_argument("--data", type=Path, default=DEFAULT_DATA, help="CSV cache path")
    fetch.add_argument("--archive", type=Path, help="Read a local official outer ZIP")
    fetch.add_argument("--refresh", action="store_true", help="Replace the cached CSV")

    run = commands.add_parser("run", help="Run both protocols and write metrics.json")
    run.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Input CSV path")
    run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Results directory")
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_REPLICATES)

    report = commands.add_parser(
        "report", help="Render a Markdown report and PNG figures from metrics"
    )
    report.add_argument("--metrics", type=Path, default=DEFAULT_OUTPUT / "metrics.json")
    report.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    args = parser.parse_args(argv)
    try:
        if args.command == "fetch-data":
            path = fetch_data(args.data, archive=args.archive, refresh=args.refresh)
        elif args.command == "run":
            if not args.data.is_file():
                raise ValueError(f"Dataset missing at {args.data}. Run model-lab fetch-data first.")
            result = run_experiment(args.data, seed=args.seed, replicates=args.bootstrap_replicates)
            args.output.mkdir(parents=True, exist_ok=True)
            path = args.output / "metrics.json"
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=args.output, delete_on_close=False
            ) as temporary:
                json.dump(result, temporary, indent=2, allow_nan=False)
                temporary.write("\n")
                temporary.close()
                Path(temporary.name).replace(path)
        else:
            from model_reliability_lab.reporting import render_report

            path = render_report(args.metrics, args.output)
    except (OSError, ValueError, BadZipFile, KeyError) as error:
        parser.error(str(error))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
