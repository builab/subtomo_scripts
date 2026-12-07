#!/usr/bin/env bash
# Copy AreTomo IMOD alignment files (.tlt and .xf) back into the matching
# Warp tilt-series folders.
#
#   warp_tiltseries/tiltstack/aretomo/T_10_ts_002_Imod/T_10_ts_002.{tlt,xf}
#     -> warp_tiltseries/tiltstack/T_10_ts_002/
#
# Usage:  ./copy_tlt_xf.sh [path/to/warp_tiltseries/tiltstack]
#         (defaults to warp_tiltseries/tiltstack in the current directory)

set -u

TILTSTACK="${1:-warp_tiltseries/tiltstack}"
ARETOMO="$TILTSTACK/aretomo"

if [[ ! -d "$ARETOMO" ]]; then
    echo "ERROR: $ARETOMO not found" >&2
    exit 1
fi

shopt -s nullglob
n_ok=0
n_warn=0

for imod_dir in "$ARETOMO"/*_Imod; do
    [[ -d "$imod_dir" ]] || continue
    name="$(basename "$imod_dir")"
    name="${name%_Imod}"                 # T_10_ts_002_Imod -> T_10_ts_002
    dest="$TILTSTACK/$name"

    if [[ ! -d "$dest" ]]; then
        echo "WARN: destination $dest does not exist, skipping $name" >&2
        ((n_warn++))
        continue
    fi

    for ext in tlt xf; do
        src="$imod_dir/$name.$ext"
        if [[ -f "$src" ]]; then
            cp -v "$src" "$dest/"
            ((n_ok++))
        else
            echo "WARN: missing $src" >&2
            ((n_warn++))
        fi
    done
done

echo "Done: $n_ok file(s) copied, $n_warn warning(s)."
