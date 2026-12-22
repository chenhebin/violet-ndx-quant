"""One verified boundary for frozen protocols, selections and results."""

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd

from .models import ModelConfig
from .project import code_digest, content_digest, digest, frame_digest


@dataclass(frozen=True)
class StudyHandle:
    directory: Path
    protocol: dict
    market_path: Path
    selection: dict | None
    selection_sha256: str | None

    def validate_prediction_market(self, market):
        frozen = pd.read_parquet(self.market_path, filters=[("date", "<=", market.date.iloc[-1])])
        overlap = market[market.date <= self.protocol["data_end"]]
        if frame_digest(frozen) != frame_digest(overlap):
            raise ValueError("Historical study data revised. Register a new study; keep the original results.")

    def completed_holdout(self):
        path = self.directory / "holdout-summary.json"
        if not path.exists():
            return None
        seal_path = self.directory / "holdout-seal.json"
        if self.protocol.get("schema_version", 1) >= 2:
            if not seal_path.exists():
                raise ValueError("Completed holdout has no integrity seal")
            seal = json.loads(seal_path.read_text())
            if seal["summary_sha256"] != digest(path) or seal["selection_sha256"] != self.selection_sha256:
                raise ValueError("Holdout summary or selection changed")
        return json.loads(path.read_text())


def open_study(project, directory, *, require_selection=False, current_code=True):
    directory = Path(directory).resolve()
    protocol_path = directory / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    modern = protocol.get("schema_version", 1) >= 2
    if modern:
        seal_path = directory / "study-seal.json"
        if not seal_path.exists() or json.loads(seal_path.read_text())["protocol_sha256"] != digest(protocol_path):
            raise ValueError("Frozen study protocol changed or seal missing")
    else:
        if current_code:
            raise ValueError("Legacy study is archived. Its code differs; register a new study for execution.")
        with project.connect() as connection:
            row = connection.execute("SELECT config FROM experiments WHERE id=?", (protocol["id"],)).fetchone()
        if row is None or content_digest(json.loads(row[0])) != content_digest(protocol):
            raise ValueError("Archived study protocol does not match its registry")
    path = project.root / protocol["market_path"]
    if digest(path) != protocol["market_sha256"]:
        raise ValueError("Frozen study data changed")
    if current_code and code_digest() != protocol["code_sha256"]:
        raise ValueError("Study code changed. Register a new study, preserving this experiment.")
    selection_path = directory / "selection.json"
    access_path = directory / "holdout-access.json"
    if (require_selection or access_path.exists()) and not selection_path.exists():
        raise ValueError("Holdout requires a frozen selection")
    selection, selection_sha256 = None, None
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        selection_sha256 = digest(selection_path)
        if modern:
            seal_path = directory / "selection-seal.json"
            if not seal_path.exists() or json.loads(seal_path.read_text())["sha256"] != selection_sha256:
                raise ValueError("Frozen selection changed or seal missing")
        if selection["code_sha256"] != protocol["code_sha256"] or selection["market_sha256"] != protocol["market_sha256"]:
            raise ValueError("Selection belongs to another study version")
        allowed = {content_digest(config) for config in protocol["configs"]}
        if set(selection["selections"]) != {str(h) for h in protocol["horizons"]}:
            raise ValueError("Selection horizons do not match protocol")
        for item in selection["selections"].values():
            ModelConfig(**item["config"]).validate()
            if content_digest(item["config"]) not in allowed:
                raise ValueError("Selected configuration was not registered")
    if access_path.exists():
        access = json.loads(access_path.read_text())
        if access.get("selection_sha256") != selection_sha256 or access.get("code_sha256") != protocol["code_sha256"]:
            raise ValueError("Selection or code changed after holdout access")
    if (directory / "holdout-summary.json").exists() and not access_path.exists():
        raise ValueError("Completed holdout has no access record")
    return StudyHandle(directory, protocol, path, selection, selection_sha256)
