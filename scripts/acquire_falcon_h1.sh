#!/usr/bin/env bash
# Download FALCON H1 (DANDI 000954) and write data/manifest.json.
# Run from the repository root on a machine that can reach dandiarchive.org.
# Usage: scripts/acquire_falcon_h1.sh [dandi_version]   (default: draft)
set -euo pipefail
VERSION="${1:-draft}"
DEST="data/raw/000954"
mkdir -p "$DEST"
python -m pip install --quiet "dandi>=0.60"
dandi download --existing refresh -o "$DEST" "https://dandiarchive.org/dandiset/000954/${VERSION}"
python scripts/build_manifest.py --root "$DEST" --dandiset 000954 --version "$VERSION" --out data/manifest.json
