"""Read-only verification of preserved history and the frozen synthetic inputs."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "results/research/historical_trust/20261208T031538Z_freeze"


def main() -> None:
    allowed = {"README.md", "HANDOVER.md", "docs/RESEARCH_LOG.md", "docs/ARTIFACT_MANIFEST.md"}
    checked = 0
    for line in subprocess.check_output(["git", "ls-tree", "-r", "63ab321"], cwd=ROOT, text=True).splitlines():
        metadata, name = line.split("\t")
        if name in allowed:
            continue
        data = (ROOT / name).read_bytes()
        got = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if got != metadata.split()[2]:
            raise AssertionError(f"accepted historical file changed: {name}")
        checked += 1
    preflight = json.loads((FREEZE / "preflight.json").read_text())
    tags = subprocess.check_output(["git", "show-ref", "--tags"], cwd=ROOT, text=True)
    assert tags == preflight["historical_tags"]
    cfg_path = ROOT / "configs/research/trust_synthetic.json"
    freeze = json.loads((FREEZE / "freeze.json").read_text())
    assert hashlib.sha256(cfg_path.read_bytes()).hexdigest() == freeze["config_sha256"]
    cfg = json.loads(cfg_path.read_text())
    for name, expected in cfg["frozen_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    local_main = subprocess.run(["git", "show-ref", "--verify", "--quiet", "refs/heads/main"], cwd=ROOT).returncode == 0
    ref_name = "main" if local_main else "origin/main"
    main_ref = subprocess.check_output(["git", "rev-parse", ref_name], cwd=ROOT, text=True).strip()
    assert main_ref == "bd234e53e3f0d6309cb1af011def4c982f0424f9"
    print(
        json.dumps(
            dict(
                passed=True,
                accepted_files_byte_preserved=checked,
                allowed_overview_updates=sorted(allowed),
                tags_unchanged=True,
                frozen_scientific_files=len(cfg["frozen_sha256"]),
                main=main_ref,
                main_ref_scope="local" if local_main else "cached origin/main, not a network verification",
                real_recording_reads=0,
                protected_reads=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
