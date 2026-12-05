# Scan animations

Eight Manim scenes (`scenes.py`), one per implementation, all scanning `3 1 7 0 4 1 6 3` and ending on `3 4 11 11 15 16 22 25`.
Re-render everything with `bash animations/render.sh`: it renders each scene at `-qm` and converts it to `gifs/<impl>.gif` with ffmpeg (30 fps, 960 px, two-pass palette).
Needs `ffmpeg` on PATH and `animations/.venv` (`uv venv --python 3.13 animations/.venv && uv pip install --python animations/.venv manim==0.22.1`).
No LaTeX is used.
