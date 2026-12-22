"""Run the registered experiment, or resume it without changing its choices."""

import argparse
import json
from pathlib import Path
from violet_nas_preview_gen.cli import load_market
from violet_nas_preview_gen.optimization import (
    registered_study,
    develop_optimization,
    compare_optimization,
    optimization_report,
)
from violet_nas_preview_gen.project import Project, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    project = Project()
    if args.study is None:
        diagnosis = json.loads(
            (project.root / ".cache/optimization/diagnosis-location.json").read_text()
        )["directory"]
        directory = registered_study(project, load_market(project), diagnosis)
        write_json(
            project.root / ".cache/optimization/study-location.json",
            {"directory": str(directory)},
        )
    else:
        directory = args.study
    print("STUDY", directory, flush=True)
    if not (directory / "comparison-access.json").exists():
        develop_optimization(project, directory)
    compare_optimization(project, directory)
    print("REPORT", optimization_report(project, directory), flush=True)


if __name__ == "__main__":
    main()
