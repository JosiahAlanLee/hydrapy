"""Render the lighting and organic material patches: a preview film and the README's stills.

    python docs/lighting_demo.py                                   # docs/lighting_preview.mp4 + docs/assets/lighting_*.jpg
    python docs/lighting_demo.py --size 1920x1080 --fps 60 --seconds 12 --out lighting.mp4 --no-stills

GPU backend (moderngl; EGL when headless).
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from hydrapy import default_patch, reset_patch, save_mp4  # noqa: E402
from hydrapy.backend_gl import GLRenderer  # noqa: E402

# patch, where the film enters it, how much faster than real time, and the moment of its still
SCENES = [("44_radiance", 2.0, 1.0, 7.0), ("45_leaf", 6.0, 3.0, 30.0), ("46_agate", 3.0, 1.0, 9.0),
          ("47_elytra", 3.0, 1.0, 4.0), ("48_mycelium", 3.0, 1.0, 9.0)]


def renderer(name, size, fps):
    reset_patch(size=size)
    runpy.run_path(os.path.join(HERE, "..", "patches", name + ".py"))
    return GLRenderer(default_patch(), size=size, fps=fps)


def film(size, fps, seconds, fade, stills):
    n = int(round(seconds * fps))
    for name, start, rate, still in SCENES:
        r = renderer(name, size, fps)
        for i in range(-2, n):                               # two frames of run-up for outputs that read each other
            r.step(start + i / fps * rate)
            if i >= 0:
                edge = min(i, n - 1 - i) / fps / max(fade, 1e-6)
                yield (r.read() * min(edge, 1.0)).astype(np.uint8)
        if stills:
            for k in (2, 1, 0):
                r.step(still - k / fps)
            Image.fromarray(r.read()).save(os.path.join(HERE, "assets", f"lighting_{name[3:]}.jpg"), quality=90)
        r.release()
        print(name, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--seconds", type=float, default=5, help="per scene")
    ap.add_argument("--fade", type=float, default=0.4, help="seconds of fade at each cut")
    ap.add_argument("--out", default=os.path.join(HERE, "lighting_preview.mp4"))
    ap.add_argument("--no-stills", action="store_true")
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.lower().split("x"))
    save_mp4(film(size, a.fps, a.seconds, a.fade, not a.no_stills), a.out, fps=a.fps)
    print(a.out)


if __name__ == "__main__":
    main()
