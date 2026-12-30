#!/bin/bash
# Builds lanepulse-l40s-kit.tar.gz (the kit folder "lanepulse/") from this directory.
# The PDF guide is rendered from guide/guide.html (A4, e.g. with Chromium's print to PDF) and kept next to it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; OUT="${1:-$PWD/lanepulse-l40s-kit.tar.gz}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
mkdir -p "$T/lanepulse/drivers"
cp -r "$HERE"/install.sh "$HERE"/check-prerequisites.sh "$HERE"/uninstall.sh "$HERE"/lib "$HERE"/READ-ME-FIRST.txt \
      "$HERE/LanePulse L40S server installation guide.pdf" "$T/lanepulse/"
chmod +x "$T"/lanepulse/*.sh
tar czf "$OUT" -C "$T" lanepulse
sha256sum "$OUT"
