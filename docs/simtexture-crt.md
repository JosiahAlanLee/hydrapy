# Live Null Run CRT TV Screens (`hydrapy.simtexture`)

`hydrapy.simtexture` generalizes `uzdoom-nullrun`'s native OpenGL 330
`simulationtexture` exporter from four-channel NCA (`docs/nca-simtexture.md`) to
five live generative channels paired with an `ops_video.py`-derived CRT display
pass and an automated linearized Rec.709 photosafety gate. No C++ changes to
`uzdoom-nullrun` are required.

## Live Channels

| Helper | Channel | State layout (`RGBA32F`) | Audio / Game coupling |
| :--- | :--- | :--- | :--- |
| `export_rd_simtexture` | Gray-Scott reaction-diffusion (`rd`) | `r=A`, `g=B`, `b=slew(B)`, `a=edge` | `beat` & `tension` nudge `feed`/`kill`; `SimTexture.Seed` injects/erases `B` |
| `export_ca_simtexture` | 18-rule outer-totalistic / Generations CA (`ca`) | `r=cell`, `g=slew(trail)`, `b=age`, `a=afterglow` | `beat` modulates update `p`, `tension` modulates `flip`; `SimTexture.Seed` revives/clears |
| `export_pixel_osc_simtexture` | Independent pixel clocks (`pixelOsc`, 4 geometries) | `r=slew(luma)`, `g=phaseKick`, `b=carrier`, `a=trail` | `beat` advances clock phase, `tension` widens detune; `SimTexture.Seed` injects phase ripples |
| `export_chladni_simtexture` | Chladni standing-wave + damped 2D acoustic tank | `r=height`, `g=velocity`, `b=slew(nodal)`, `a=contour` | `beat` & `tension` morph eigenmodes `(n, m)`; `SimTexture.Seed` drops radial acoustic ripples |
| `export_nca_simtexture` | Four-channel `NCAModel` (via `hydrapy.nca`) | Raw 4-channel NCA state | `SimTexture.Seed` adds to `seedChannels[i]` or erases all channels (`amount < 0`) |

## CRT Display Pass (`CRTConfig`)

Every display shader runs in a single GLSL 330 pass using `state` (unit 0) and
`baseTexture` (unit 1), porting HydraPy's `ops_video.py` analog video primitives:

- **NTSC `yiq`** horizontal chroma bleed and delay (`crt_chroma`, `crt_shift`)
- **`ruttetra`** vertical scanline displacement (`crt_ruttetra`, skipped when `0`)
- **`linejitter`** horizontal tracking error + slow timebase wobble (`crt_jitter`, `crt_wobble`, quantized to 6 Hz drift so it never creates >2 Hz regional flashes)
- **CRT tube optics**: barrel curvature (`crt_curvature`), scanlines (`crt_scanline`), phosphor triad grille, vignette, phosphor palette (`amber`, `phosphor`, `cyan`, `monochrome`, `raw`), and `baseTexture` grime/bezel composite (`crt_base_mix`).

## Quick Start

```python
from hydrapy.simtexture import (
    CRTConfig,
    check_photosafe,
    export_ca_simtexture,
    export_chladni_simtexture,
    export_pixel_osc_simtexture,
    export_rd_simtexture,
    render_simtexture_frames,
    write_tv_suite,
)

screens = [
    export_chladni_simtexture("NRTV_CHLD", crt=CRTConfig(palette="amber", ruttetra_amount=0.045)),
    export_rd_simtexture("NRTV_RD", crt=CRTConfig(palette="amber")),
    export_ca_simtexture("NRTV_CA", mode="star-wars", crt=CRTConfig(palette="phosphor")),
    export_pixel_osc_simtexture("NRTV_OSC", geometry=1, crt=CRTConfig(palette="cyan")),
]

# Verify each screen on the real OpenGL 330 ABI before dropping into a PK3:
for bundle in screens:
    frames = render_simtexture_frames(bundle, frames=60)
    report = check_photosafe(frames, fps=bundle.updaterate)
    assert report["passed"], (bundle.name, report)

# Emit shaders/*.frag, GLDEFS.simtv, ZSCRIPT.simtv (NRHeavy.GetBeat + SimTexture.Seed), and manifest.json:
write_tv_suite(screens, "out/nullrun_simtv")
```

## Photosafety Gate (`check_photosafe`)

`check_photosafe(frames, fps=15.0)` implements Null Run's exact linearized sRGB
Rec.709 `16×8` regional luminance test:

- Maximum global and regional frame-to-frame luminance step `< 10%` (`0.10`)
- Zero opposite-sign `>= 10%` regional flash pairs within any 1-second window

All four procedural generators (`rd`, `ca`, `pixel_osc`, `chladni`) maintain a
slew-limited visual channel in `RGBA32F` so live beat shifts and `SimTexture.Seed`
impacts stay smooth and photosafe. Trained `nca` models should still be checked
on capture with `render_simtexture_frames` + `check_photosafe` before shipping.
