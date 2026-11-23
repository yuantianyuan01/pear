#!/usr/bin/env bash
# Makes the ovrtx that galaxea_dojo's simulators render with when their renderer is rtx (GALAXEA_DOJO_RENDERER=rtx,
# GalaxeaDojoProcesses.RTX_SITE): the galaxea_dojo Python's own ovrtx, hard-linked into
# GALAXEA_DOJO_ROOT/.runtime/ovrtx_dlss_rr, with its DLSS ray reconstruction library swapped for 310.1.0. The one ovrtx
# ships fails at every frame on these machines' driver (R580: NGX CreateFeature 0xbad00002); 310.1.0 is NVIDIA's
# (github.com/NVIDIA/DLSS d489595, lib/Linux_x86_64/rel), checked here by its SHA-256. Run it once per checkout:
#   GALAXEA_DOJO_ROOT=<checkout> GALAXEA_DOJO_PYTHON=<its Python> RR_LIBRARY=<libnvidia-ngx-dlssd.so.310.1.0> \
#     bash scripts/galaxea_dojo_rtx_site.sh
set -euo pipefail

SITE=${GALAXEA_DOJO_ROOT:?the galaxea_dojo checkout}/.runtime/ovrtx_dlss_rr
RR_SHA256=577b626dbb34f2a82c0c134ac24f2227c599ae05e3ccb98f20cb1ccfeb2d6855
if [ -e "$SITE" ]; then
  echo "$SITE exists: remove it to make it again" >&2
  exit 1
fi
echo "$RR_SHA256  ${RR_LIBRARY:?the DLSS RR library 310.1.0}" | sha256sum --check --quiet -
OVRTX=$("${GALAXEA_DOJO_PYTHON:?the Python of the galaxea_dojo environment}" -c \
  'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("ovrtx").origin))')
mkdir -p "$SITE"
cp -al "$OVRTX" "$SITE/ovrtx" # hard links: the same filesystem, no copy
PLUGINS=$SITE/ovrtx/bin/plugins/rtx
rm "$PLUGINS"/libnvidia-ngx-dlssd.so.* # this site's links only: the Python's ovrtx keeps its own
cp "$RR_LIBRARY" "$PLUGINS/"
echo "made $SITE: $(basename "$RR_LIBRARY") in place of ovrtx's own"
