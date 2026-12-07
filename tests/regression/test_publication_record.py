"""Protect accepted negative/positive records and recovered provenance during publication."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def test_all_accepted_result_blobs_and_history_survive():
    manifest = json.loads((ROOT / "docs/publication/ACCEPTED_RESULTS.json").read_text())
    subprocess.run(["git", "merge-base", "--is-ancestor", manifest["baseline_commit"], "HEAD"], cwd=ROOT, check=True)
    current = {}
    for line in git("ls-tree", "-r", "HEAD", "results").splitlines():
        meta, path = line.split("\t", 1)
        current[path] = meta.split()[2]
    assert len(manifest["git_blobs"]) == 1088
    for path, blob in manifest["git_blobs"].items():
        assert current.get(path) == blob, f"Accepted result removed or changed: {path}"


def test_recovered_archival_evidence_matches_original_bytes():
    manifest = json.loads((ROOT / "docs/publication/RECOVERED_FILES.json").read_text())
    checked = 0
    for group in [
        "external_outputs",
        "execution_helpers",
        "unexecuted_drafts",
        "additional_supporting_files",
        "temporary_log_inventory",
    ]:
        for record in manifest[group]:
            rel = record.get("publication_path")
            if not rel or not rel.startswith("archive/"):
                continue
            path = ROOT / rel
            assert path.is_file(), rel
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], rel
            checked += 1
    assert checked == 101
    assert manifest["new_scientific_experiments"] == 0
    assert manifest["raw_dataset_files_added"] == 0


def test_publication_entrypoint_links_resolve_and_data_are_excluded():
    for rel in ["README.md", "docs/RESEARCH_INDEX.md", "docs/REPRODUCIBILITY.md", "archive/README.md"]:
        path = ROOT / rel
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if target.startswith(("http:", "https:", "#")):
                continue
            target = unquote(target.split("#", 1)[0])
            assert (path.parent / target).resolve().exists(), f"{rel}: missing {target}"
    assert git("ls-files", "data/raw", "data/cache", ".env", ".sync") == ""
    tracked = git("ls-files").splitlines()
    assert not any(p.endswith((".nwb", ".mat", ".tar.gz", ".bundle", ".pyc")) for p in tracked)
