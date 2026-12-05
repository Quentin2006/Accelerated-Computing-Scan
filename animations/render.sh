#!/usr/bin/env bash
# Render all scan animations, or pass implementation names to render only those.
# Needs animations/.venv (see README) and ffmpeg on PATH.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"

ORDER=(seq naive kogge-stone kogge-stone-double-buffering scan-scan-add
       register-tiling inter-block-scan cub)
declare -A SCENE=(
  [seq]=SeqScene
  [naive]=NaiveScene
  [kogge-stone]=KoggeStoneScene
  [kogge-stone-double-buffering]=KoggeStoneDBScene
  [scan-scan-add]=ScanScanAddScene
  [register-tiling]=RegisterTilingScene
  [inter-block-scan]=InterBlockScanScene
  [cub]=CubScene
)

if (($#)); then
  ORDER=("$@")
fi
for name in "${ORDER[@]}"; do
  if [[ -z ${SCENE[$name]-} ]]; then
    printf 'Unknown implementation: %s\n' "$name" >&2
    exit 1
  fi
done

mkdir -p gifs
for name in "${ORDER[@]}"; do
  cls=${SCENE[$name]}
  echo "== $name ($cls)"
  manim -qm --disable_caching scenes.py "$cls"
  ffmpeg -y -v error -i "media/videos/scenes/720p30/$cls.mp4" -filter_complex \
    "[0:v] fps=${FPS:-30},scale=960:-1:flags=lanczos,split[a][b];\
 [a]palettegen=max_colors=256:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle" \
    "gifs/$name.gif"
done
echo "done: ${#ORDER[@]} gifs rendered in animations/gifs/"
