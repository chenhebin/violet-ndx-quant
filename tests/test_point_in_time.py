"""An as-of forecast must choose the archive that existed by its cutoff."""

import pandas as pd
import pytest

from violet_nas_preview_gen.pit.archive import select_archive, utc_timestamp
from violet_nas_preview_gen.project import Project, digest, write_json


def archive(project, name, timing, rows):
    target = project.data / "derived" / name / "continuous.parquet"
    target.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(target, index=False)
    write_json(
        target.parent / "manifest.json",
        {
            "path": str(target.relative_to(project.root)),
            "created_at": timing,
            "sha256": digest(target),
        },
    )
    return target


def day(date, close, *, hour=22, retrieved_hour=22):
    return {
        "date": date,
        "close": close,
        "available_at": f"{date}T{hour:02d}:00:00Z",
        "retrieved_at": f"{date}T{retrieved_hour:02d}:10:00Z",
        "complete": True,
    }


def test_newer_archive_cannot_revise_earlier_cutoff(tmp_path):
    project = Project(tmp_path)
    archive(project, "first", "2026-10-01T22:30:00Z", [day("2026-10-01", 100)])
    archive(
        project,
        "revision",
        "2026-10-02T22:30:00Z",
        [
            day("2026-10-01", 130),
            day("2026-10-02", 135),
        ],
    )
    cutoff = "2026-10-02T17:30:00+08:00"
    before = select_archive(project, cutoff).prefix_at(cutoff)
    assert before.close.to_list() == [100]
    cutoff = "2026-10-02T23:00:00Z"
    after = select_archive(project, cutoff).prefix_at(cutoff)
    assert after.close.to_list() == [130, 135]
    with pytest.raises(ValueError, match="No locally archived"):
        select_archive(project, "2026-10-01T22:29:59Z")


def test_archive_rejects_holes_and_changed_bytes(tmp_path):
    project = Project(tmp_path)
    broken = archive(
        project,
        "invalid",
        "2026-10-03T23:00:00Z",
        [
            day("2026-10-01", 100),
            {**day("2026-10-02", 110), "retrieved_at": "2026-10-04T00:00:00Z"},
            day("2026-10-03", 120),
        ],
    )
    cutoff = "2026-10-03T23:01:00Z"
    with pytest.raises(ValueError, match="contiguous"):
        select_archive(project, cutoff).prefix_at(cutoff)
    broken.write_bytes(b"edited")
    with pytest.raises(ValueError, match="checksum"):
        select_archive(project, cutoff)
    with pytest.raises(ValueError, match="time zone"):
        utc_timestamp("2026-10-01T22:30:00")
