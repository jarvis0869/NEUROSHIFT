#!/usr/bin/env bash
# Reassemble PRI-T parts staged from the Mac and verify against the Mac SHA-256.
# Usage: scripts/prit_reassemble_verify.sh <staged_dir> <expected_sha256> <dest_dir>
set -euo pipefail
src="$1"; expected="$2"; dest="$3"
mkdir -p "$dest"
cat $(ls "$src"/PRIT_part_* | sort) > "$dest/PRIT_paper_data.tar.gz"
got=$(sha256sum "$dest/PRIT_paper_data.tar.gz" | cut -d' ' -f1)
echo "bytes: $(stat -c %s "$dest/PRIT_paper_data.tar.gz")"
echo "expected: $expected"; echo "got:      $got"
[ "$got" = "$expected" ] || { echo "SHA-256 MISMATCH"; exit 1; }
gzip -t "$dest/PRIT_paper_data.tar.gz" && echo "gzip CRC ok"
tar -tzf "$dest/PRIT_paper_data.tar.gz" > "$dest/PRIT_listing.txt" && echo "tar listing ok: $(wc -l < "$dest/PRIT_listing.txt") entries"
