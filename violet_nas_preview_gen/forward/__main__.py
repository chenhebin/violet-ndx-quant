"""Manage the prospective shadow forecasts and their single evaluation."""

import argparse
import json
from pathlib import Path

from violet_nas_preview_gen.forward.journal import issue, status
from violet_nas_preview_gen.forward.protocol import register
from violet_nas_preview_gen.forward.scoring import evaluate
from violet_nas_preview_gen.project import Project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("register")
    for name in ("status", "issue", "evaluate"):
        command.add_parser(name).add_argument("--protocol", required=True, type=Path)
    args = parser.parse_args()
    project = Project()
    try:
        if args.command == "register":
            with project.lock("forward-registration"):
                result = {"protocol": str(register(project).relative_to(project.root))}
        else:
            directory = args.protocol.resolve()
            operation = {"status": status, "issue": issue, "evaluate": evaluate}[
                args.command
            ]
            result = operation(project, directory)
            if isinstance(result, Path):
                result = {"record": str(result)}
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
