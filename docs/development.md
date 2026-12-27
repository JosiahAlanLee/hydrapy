# Development

[Documentation](README.md) · [Project home](../README.md)

## Writing an op

Ops are plain declarations; both backends pick them up at once:

```python
import numpy as np
from hydrapy import *

def np_solarize(c, threshold, env):             # NumPy twin: c is (H, W, 4); params may be (H, W) arrays
    rgb = np.where(c[..., :3] > threshold, 1.0 - c[..., :3], c[..., :3])
    return np.concatenate([rgb, c[..., 3:]], axis=-1)

add_op(Op("solarize", "color", [Input("threshold", "float", 0.5)], np=np_solarize,
          glsl="vec3 rgb = mix(_c0.rgb, 1.0 - _c0.rgb, step(threshold, _c0.rgb)); return vec4(rgb, _c0.a);"))

osc(10).solarize(0.6).out()
```

Kinds are `src`, `coord`, `color`, `combine`, `combineCoord`, `texture`; the fixed first arguments
are Hydra's (`_st`, `_c0`, `_c1`, plus `_tex` for texture ops). GLSL bodies may use `time`,
`resolution`, `gl_FragCoord` and the helpers (`_noise`, `_luminance`, `_rgbToHsv`, `_hsvToRgb`,
`_hash11/21/22/31` (Hydra's sin hashes), `_h11/21/22/31` (sin-free, bit-exact with NumPy), `_bayer4`, `_segd`, `_rot3`).

## Layout

```
hydrapy/core.py        Chain, Op registry, Output/Patch, Image/Video/Camera
hydrapy/ops.py         core ops: GLSL body + NumPy twin
hydrapy/noise.py       simplex noise, hashes, HSV — NumPy and GLSL
hydrapy/signals.py     Lfo/Seq/Clock/Env/SH/Drift/Fn/Audio, with JS emission
hydrapy/backend_np.py  CPU renderer
hydrapy/glsl.py        chain -> multi-pass GLSL compiler
hydrapy/backend_gl.py  moderngl renderer, headless and windowed
hydrapy/compare.py     fixed-frame CPU/GPU metrics and pixel-diff reports
hydrapy/ops_paint.py   painted-film ops: stain alpha drops crackle veins scratches dust bleed bake pan
hydrapy/ops_3d.py      plane3d sphere3d cylinder3d
hydrapy/ops_glitch.py  tear, shred (entropy-locked glitch feedback)
hydrapy/ops_video.py   psort ruttetra contours sinefold bits shear · yiq linejitter headswitch dropouts ringing · filmstock gate
hydrapy/ops_stroke.py  harmonograph wave arc dab charcoal smear · halftone boil polarRepeat
hydrapy/nca.py         neural cellular automata: NCA texture, NumPy/GLSL steppers
hydrapy/nca_train.py   train an NCA from one image (PyTorch)
hydrapy/physarum.py    Physarum agents (NumPy, GL, WebGL2)
hydrapy/passes.py      textures drawn by several shader passes from one plan (desktop GL and WebGL2)
hydrapy/radiance.py    Radiance: 2D global illumination by reciprocal holographic radiance cascades
hydrapy/venation.py    Venation: vein trees from first-passage percolation
hydrapy/colony.py      Colony: rule trees, the cell simulation, its events and signals
hydrapy/colony_look.py cell anatomy: plant, frogspawn, coral (GLSL and NumPy)
hydrapy/decisions.py   Decisions: a colony's rules drawn as a growing plant
hydrapy/ops_organic.py grow pulse tissue agate cells iridesce
hydrapy/ops_marble.py  inkdrop tine swirl ripple disc (mathematical marbling)
hydrapy/vector.py      paths, Harmonograph/Rose/Contours, XY beam out, plotter SVG, streamlines
hydrapy/analysis.py    Beats (beat tracking, onsets), Flow (optical flow)
hydrapy/mint.py        Mint: per-mint draws, fx(params) and features replayed in the page; switch()
hydrapy/drawing.py     Text, Lines (SVG flattener), plant()/meadow(), to_svg()
hydrapy/cellular.py    MultiCA1D engine, Cellular animation/glyph source
hydrapy/ops_fields.py  orbitVoronoi, SDF primitives/combinations/masks/contours
hydrapy/ops_material.py height-field normals, relighting, environment and refraction maps
hydrapy/sdf3d.py       composable 3D fields and raymarching
hydrapy/wire.py        spline, sweep and lathe wire geometry
hydrapy/timeline.py    parameter tracks and cue timelines
hydrapy/geometry.py    subdivision, coherent fuzzy paths, flora JSON projection
hydrapy/recipes.py     handpainted(), mothlight(), film(), vhs(), super8(), studie(), cutout()
hydrapy/live.py        CvIn/CvOut, OscIn/OscOut, Midi, Link, Probe, Soundtrack (drawn sound), VideoOut, per-frame hooks
hydrapy/synth.py       image quilting, Quilt frame bank
hydrapy/export.py      GIF/MP4/PNG/ANSI, Hydra JS, Python, standalone HTML runtime, fxhash projects
hydrapy/encoding.py    encoder discovery, selection and streaming video output
hydrapy/hydra_js.py     the JavaScript evaluator behind it
hydrapy/hydra_import.py Hydra JS -> patch
hydrapy/cli.py
patches/               numbered examples and demoscene patches; patches/models/ holds trained NCA rules
docs/tour.py           renders docs/tour.mp4, the feature tour
docs/optable.py        regenerates docs/operators.md from the registry
tests/                 tests including CPU/GPU parity, exports and audio timing
```

## Compare CPU and GLSL frames

```sh
hydrapy compare patches/03_feedback_rd.py --time 2 --warmup 30 --size 320x180 -o build/compare
```

The command loads the patch twice so mutable feedback and probes are independent, renders the same warm-up timestamps on NumPy and GLSL, then writes `cpu.png`, `glsl.png`, an amplified absolute `diff.png`, and `report.json`. The report records frame hashes, per-channel and whole-frame error, differing-pixel counts, the tolerance threshold, and all timing/sampling options. `--threshold 2` counts pixels whose largest channel difference is at most 2 as matching; it does not hide the raw error metrics. `--diff-scale` controls only the visualization.

A nonzero difference is diagnostic evidence, not automatic proof of a bug: floating-point rounding, texture filtering, unsupported operations, external inputs, and stateful feedback can all diverge. Use a fixed size and deterministic patch, and inspect the images alongside the report.

## Check a change

```sh
python -m pip install -e ".[test,osc,video,vector]"
python -m pytest -q
```

PRs run the CPU suite on Python 3.9 and 3.13. Install the `gpu` extra for GPU tests;
these need a working GL context. Encoded-video inspection also uses `ffprobe`.
Optional integrations are skipped when their dependencies are unavailable. See
[maintenance checks](maintenance.md) for the CI environment, saved test reports,
repeatable GPU measurements and the separate physical-audio test protocol.

## Maintain the operator reference

Edit operator declarations in `hydrapy/ops*.py`, then regenerate the
[operator reference](operators.md) from the repository root:

```sh
python docs/optable.py
python docs/optable.py --print
```

The generator writes only `docs/operators.md`; the project README stays a short
entry point. Add new tutorials to the [documentation index](README.md).
