"""Render the lighting, organic material and colony patches: preview films and the README's stills.

    python docs/lighting_demo.py                                   # docs/lighting_preview.mp4 + docs/assets/lighting_*.jpg
    python docs/lighting_demo.py --film living --pace 5 --seconds 11    # docs/living_preview.mp4 + docs/assets/living_*.jpg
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

from hydrapy import Colony, default_patch, reset_patch, save_mp4  # noqa: E402
from hydrapy.backend_gl import GLRenderer  # noqa: E402

# patch, where the film enters it, how much faster than real time, and the moment of its still
SCENES = [("44_radiance", 2.0, 1.0, 7.0), ("45_leaf", 6.0, 3.0, 30.0), ("46_agate", 3.0, 1.0, 9.0),
          ("47_elytra", 3.0, 1.0, 4.0), ("48_mycelium", 3.0, 1.0, 9.0)]
LIVING = [("49_frogspawn", 0.0, 1.0, 38.0), ("50_epidermis", 0.0, 1.0, 31.5), ("51_reef", 0.0, 1.0, 24.0),
          ("52_garden_of_forking", 0.0, 1.0, 34.5)]
LIVES = {"49_frogspawn": 48.0, "50_epidermis": 48.0, "51_reef": 60.0, "52_garden_of_forking": 48.0}   # story seconds


def renderer(name, size, fps, pace=1.0):
    Colony.pace = pace
    reset_patch(size=size)
    runpy.run_path(os.path.join(HERE, "..", "patches", name + ".py"))
    return GLRenderer(default_patch(), size=size, fps=fps)


def film(scenes, label, size, fps, seconds, fade, stills, pace):
    for name, start, rate, still in scenes:
        n = int(min(seconds, LIVES.get(name, 1e9) / pace) * fps)       # stop before a story starts over
        r = renderer(name, size, fps, pace)
        for i in range(-2, n):                               # two frames of run-up for outputs that read each other
            r.step(start + i / fps * rate)
            if i >= 0:
                edge = min(i, n - 1 - i) / fps / max(fade, 1e-6)
                yield (r.read() * min(edge, 1.0)).astype(np.uint8)
        if stills:
            for k in (2, 1, 0):
                r.step(still / pace - k / fps)
            Image.fromarray(r.read()).save(os.path.join(HERE, "assets", f"{label}_{name[3:]}.jpg"), quality=90)
        r.release()
        print(name, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--seconds", type=float, default=5, help="per scene")
    ap.add_argument("--fade", type=float, default=0.4, help="seconds of fade at each cut")
    ap.add_argument("--film", choices=("lighting", "living"), default="lighting")
    ap.add_argument("--pace", type=float, default=1.0, help="how fast colonies live; everything else keeps real time")
    ap.add_argument("--out", help="default: docs/<film>_preview.mp4")
    ap.add_argument("--no-stills", action="store_true")
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.lower().split("x"))
    out = a.out or os.path.join(HERE, f"{a.film}_preview.mp4")
    scenes = LIVING if a.film == "living" else SCENES
    save_mp4(film(scenes, a.film, size, a.fps, a.seconds, a.fade, not a.no_stills, a.pace), out, fps=a.fps)
    print(out)


if __name__ == "__main__":
    main()
