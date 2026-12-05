"""Generalized uzdoom-nullrun OpenGL 330 SimTexture exporter, CRT display pass, and photosafety gate.

Exports live HydraPy generative simulations (Gray-Scott ``rd``, outer-totalistic ``ca``,
independent ``pixelOsc`` phase clocks, beat-coupled ``chladni`` acoustic wave tanks, and
four-channel ``nca`` models) as standalone GLSL 330 ``step`` + ``display`` shaders targeting
``uzdoom-nullrun``'s native ``simulationtexture`` OpenGL backend without requiring engine C++
changes.

The display pass ports HydraPy's ``ops_video.py`` analog video vocabulary (NTSC ``yiq``
chroma bleed/delay, ``ruttetra`` scanline displacement, and ``linejitter`` horizontal tracking
wobble) onto a CRT phosphor tube composited with the map's ``baseTexture``.

Every built-in simulation keeps a slew-limited visual state channel so live TV surfaces stay
within Null Run's photosensitivity rule (linearized Rec.709 global and 16x8 regional luminance
step < 10% per frame pair and zero opposite-sign >= 10% flash pairs within 1 second), verified
by :func:`check_photosafe` and :func:`render_simtexture_frames`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Callable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .nca import NCAModel, export_simtexture_glsl as export_nca_raw_glsl
from .ops_automata import CA_MODES, CA_RULES, _glsl_table as _ca_glsl_table

# Exact ABI constants from uzdoom-nullrun/src/r_data/simtexture.cpp
SIMTEXTURE_MIN_RES = 128
SIMTEXTURE_MAX_RES = 512
SIMTEXTURE_MAX_RATE = 35.0
SIMTEXTURE_MAX_PARAMS = 64
SIMTEXTURE_MAX_SEEDS = 32

RESERVED_UNIFORMS = frozenset({
    "time",
    "dt",
    "previousState",
    "state",
    "baseTexture",
    "seeds",
    "seedChannels",
    "seedCount",
    "initializing",
})

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TEXNAME_RE = re.compile(r"^[A-Za-z0-9_]+$")

# Exact vertex shader from uzdoom-nullrun/src/common/rendering/gl/gl_simtexture.cpp
SIMTEXTURE_VERTEX_GLSL = """#version 330 core
out vec2 uv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# Built-in CRT phosphor palettes: (shadow, midtone, highlight) in [0, 1] sRGB
CRT_PALETTES: Mapping[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = {
    "amber": ((0.045, 0.042, 0.036), (0.56, 0.36, 0.14), (0.88, 0.65, 0.29)),
    "phosphor": ((0.030, 0.055, 0.042), (0.16, 0.50, 0.33), (0.56, 0.88, 0.66)),
    "cyan": ((0.032, 0.050, 0.068), (0.16, 0.44, 0.54), (0.54, 0.84, 0.90)),
    "monochrome": ((0.045, 0.048, 0.050), (0.42, 0.45, 0.47), (0.80, 0.83, 0.85)),
    "raw": ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (1.0, 1.0, 1.0)),
}

_GLSL_HASH_HELPERS = """
float _h11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}
float _h21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float _h31(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return fract((p3.x + p3.y) * p3.z);
}
float _luminance(vec3 rgb) {
  return dot(rgb, vec3(0.2126, 0.7152, 0.0722));
}
"""


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not _TEXNAME_RE.match(name):
        raise ValueError(f"Invalid simulationtexture name {name!r}: expected [A-Za-z0-9_]+")
    return name


def _validate_resolution_and_rate(resolution: int, updaterate: float) -> Tuple[int, float]:
    if not isinstance(resolution, (int, np.integer)) or isinstance(resolution, bool):
        raise ValueError(f"resolution must be an integer, got {resolution!r}")
    res = int(resolution)
    if res < SIMTEXTURE_MIN_RES or res > SIMTEXTURE_MAX_RES:
        raise ValueError(
            f"resolution must be in {SIMTEXTURE_MIN_RES}..{SIMTEXTURE_MAX_RES}, got {res}"
        )
    rate = float(updaterate)
    if not math.isfinite(rate) or rate <= 0.0 or rate > SIMTEXTURE_MAX_RATE:
        raise ValueError(f"updaterate must be finite in (0, {SIMTEXTURE_MAX_RATE}], got {updaterate!r}")
    return res, rate


def validate_parameters(params: Mapping[str, float]) -> dict[str, float]:
    """Validate parameter names and values against uzdoom-nullrun's SimTextures::Parse rules."""
    if len(params) > SIMTEXTURE_MAX_PARAMS:
        raise ValueError(f"At most {SIMTEXTURE_MAX_PARAMS} parameters allowed, got {len(params)}")
    out: dict[str, float] = {}
    for key, raw in params.items():
        if not isinstance(key, str) or not _IDENT_RE.match(key):
            raise ValueError(f"Invalid GLSL parameter identifier: {key!r}")
        if key in RESERVED_UNIFORMS:
            raise ValueError(f"Parameter name {key!r} collides with reserved SimTexture uniform")
        val = float(raw)
        if not math.isfinite(val) or abs(val) > 1e6:
            raise ValueError(f"Parameter {key!r} must be finite with |v| <= 1e6, got {raw!r}")
        out[key] = val
    return out


def _f32(val: float) -> str:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float literal: {val!r}")
    s = f"{f:.7g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


@dataclass(frozen=True)
class CRTConfig:
    """Configuration for the ops_video-inspired CRT display shader pass."""

    palette: str = "amber"
    yiq_chroma: float = 0.016
    yiq_shift: float = 0.003
    ruttetra_amount: float = 0.0
    ruttetra_lines: float = 64.0
    jitter_amount: float = 0.0022
    wobble: float = 0.0010
    scanline: float = 0.22
    curvature: float = 0.07
    base_mix: float = 0.22
    gain: float = 0.86

    def __post_init__(self) -> None:
        if self.palette not in CRT_PALETTES:
            raise ValueError(f"Unknown CRT palette {self.palette!r}; choose from {sorted(CRT_PALETTES)}")
        for attr in (
            "yiq_chroma",
            "yiq_shift",
            "ruttetra_amount",
            "ruttetra_lines",
            "jitter_amount",
            "wobble",
            "scanline",
            "curvature",
            "base_mix",
            "gain",
        ):
            v = float(getattr(self, attr))
            if not math.isfinite(v):
                raise ValueError(f"CRTConfig.{attr} must be finite, got {v!r}")
        if self.ruttetra_lines < 8.0 or self.ruttetra_lines > 256.0:
            raise ValueError(f"CRTConfig.ruttetra_lines must be in [8, 256], got {self.ruttetra_lines}")
        if not (0.0 <= self.scanline <= 0.75):
            raise ValueError(f"CRTConfig.scanline must be in [0, 0.75], got {self.scanline}")
        if not (0.0 <= self.curvature <= 0.35):
            raise ValueError(f"CRTConfig.curvature must be in [0, 0.35], got {self.curvature}")
        if not (0.0 <= self.base_mix <= 1.0):
            raise ValueError(f"CRTConfig.base_mix must be in [0, 1], got {self.base_mix}")
        if not (0.0 <= self.gain <= 1.5):
            raise ValueError(f"CRTConfig.gain must be in [0, 1.5], got {self.gain}")

    def parameters(self) -> dict[str, float]:
        return {
            "crt_chroma": float(self.yiq_chroma),
            "crt_shift": float(self.yiq_shift),
            "crt_ruttetra": float(self.ruttetra_amount),
            "crt_jitter": float(self.jitter_amount),
            "crt_wobble": float(self.wobble),
            "crt_scanline": float(self.scanline),
            "crt_curvature": float(self.curvature),
            "crt_base_mix": float(self.base_mix),
            "crt_gain": float(self.gain),
        }


@dataclass
class SimTextureBundle:
    """Self-contained uzdoom-nullrun simulationtexture export."""

    name: str
    kind: str
    step: str
    display: str
    resolution: int = 256
    updaterate: float = 15.0
    parameters: dict[str, float] = field(default_factory=dict)
    crt: Optional[CRTConfig] = None

    def __post_init__(self) -> None:
        self.name = _validate_name(self.name)
        self.resolution, self.updaterate = _validate_resolution_and_rate(self.resolution, self.updaterate)
        self.parameters = validate_parameters(self.parameters)

    def gldefs(self, shader_prefix: str = "shaders") -> str:
        """Return a GLDEFS ``simulationtexture`` declaration for uzdoom-nullrun."""
        prefix = shader_prefix.strip("/")
        slug = self.name.lower()
        step_path = f"{prefix}/{slug}_step.frag" if prefix else f"{slug}_step.frag"
        disp_path = f"{prefix}/{slug}_display.frag" if prefix else f"{slug}_display.frag"
        lines = [
            f"simulationtexture {self.name}",
            "{",
            f'    stepshader "{step_path}"',
            f'    displayshader "{disp_path}"',
            f"    resolution {self.resolution}",
            f"    updaterate {_f32(self.updaterate)}",
        ]
        for key, val in self.parameters.items():
            lines.append(f"    parameter {key} {_f32(val)}")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def write(
        self,
        output_dir: Union[str, Path],
        *,
        shader_prefix: str = "shaders",
        include_gldefs: bool = True,
        include_zscript: bool = False,
    ) -> dict[str, Path]:
        """Write step/display shaders (and optional GLDEFS / ZScript / manifest) to disk."""
        root = Path(output_dir)
        prefix = shader_prefix.strip("/")
        slug = self.name.lower()
        shader_dir = root / prefix if prefix else root
        shader_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}

        step_file = shader_dir / f"{slug}_step.frag"
        disp_file = shader_dir / f"{slug}_display.frag"
        step_file.write_text(self.step, encoding="utf-8")
        disp_file.write_text(self.display, encoding="utf-8")
        written["step"] = step_file
        written["display"] = disp_file

        if include_gldefs:
            gldefs_file = root / f"GLDEFS.{slug}"
            gldefs_file.write_text(self.gldefs(shader_prefix=shader_prefix), encoding="utf-8")
            written["gldefs"] = gldefs_file
        if include_zscript:
            zs_file = root / f"ZSCRIPT.{slug}"
            zs_file.write_text(zscript_tv_driver([self]), encoding="utf-8")
            written["zscript"] = zs_file
        return written


def crt_display_glsl(
    decode_body: str,
    *,
    crt: CRTConfig,
    extra_uniforms: Sequence[str] = (),
) -> str:
    """Build a GLSL 330 ``display`` shader combining a state decoder with ops_video CRT optics.

    ``decode_body`` is the body of ``vec3 _decodeState(vec4 s, vec2 q)`` mapping an RGBA32F
    simulation texel ``s`` into a linear/sRGB signal color in ``[0, 1]``.

    The CRT pass implements:
    * Gentle glass barrel curvature & bezel vignette.
    * ``ops_video.py`` ``linejitter`` horizontal tracking error + slow timebase wobble.
    * Optional ``ops_video.py`` ``ruttetra`` vertical scanline elevation when ``crt_ruttetra > 0``.
    * ``ops_video.py`` NTSC ``yiq`` chroma horizontal bleed and phase delay.
    * Phosphor palette grading, scanlines, subtle aperture grille, and ``baseTexture`` composite.
    """
    c0, c1, c2 = CRT_PALETTES[crt.palette]
    use_palette = crt.palette != "raw"
    uniform_lines = [
        "uniform sampler2D state;",
        "uniform sampler2D baseTexture;",
        "uniform float time;",
        "uniform float dt;",
        "uniform float beat;",
        "uniform float tension;",
        "uniform float crt_chroma;",
        "uniform float crt_shift;",
        "uniform float crt_ruttetra;",
        "uniform float crt_jitter;",
        "uniform float crt_wobble;",
        "uniform float crt_scanline;",
        "uniform float crt_curvature;",
        "uniform float crt_base_mix;",
        "uniform float crt_gain;",
    ]
    seen = {line.split()[-1].rstrip(";") for line in uniform_lines}
    for name in extra_uniforms:
        if name not in seen and name not in RESERVED_UNIFORMS:
            uniform_lines.append(f"uniform float {name};")
            seen.add(name)

    palette_glsl = (
        f"""vec3 _gradePhosphor(vec3 raw) {{
  float l = clamp(_luminance(raw), 0.0, 1.0);
  vec3 c0 = vec3({_f32(c0[0])}, {_f32(c0[1])}, {_f32(c0[2])});
  vec3 c1 = vec3({_f32(c1[0])}, {_f32(c1[1])}, {_f32(c1[2])});
  vec3 c2 = vec3({_f32(c2[0])}, {_f32(c2[1])}, {_f32(c2[2])});
  vec3 graded = l < 0.5 ? mix(c0, c1, l * 2.0) : mix(c1, c2, (l - 0.5) * 2.0);
  return mix(graded, clamp(raw, 0.0, 1.0), 0.18);
}}"""
        if use_palette
        else """vec3 _gradePhosphor(vec3 raw) {
  return clamp(raw, 0.0, 1.0);
}"""
    )

    return f"""#version 330 core
in vec2 uv;
out vec4 fragColor;
{chr(10).join(uniform_lines)}
{_GLSL_HASH_HELPERS}
vec3 _decodeState(vec4 s, vec2 q) {{
{decode_body}
}}
{palette_glsl}

vec2 _barrel(vec2 p, float k) {{
  vec2 d = p - 0.5;
  float r2 = dot(d, d);
  return 0.5 + d * (1.0 + k * r2);
}}

vec2 _applyLineJitter(vec2 p, vec2 res) {{
  float line = floor(p.y * res.y);
  // Quantized to 6 Hz tracking drift so horizontal jitter never triggers >2 Hz regional flashing.
  float frame = floor(time * 6.0);
  float j = (_h21(vec2(line, frame + 17.0)) - 0.5) * 2.0;
  float band = 0.5 + 0.5 * sin(line * 0.045 + time * 1.15);
  float wobble = sin(p.y * 18.0 + time * 1.8 + beat * 0.35) * crt_wobble;
  float scale = crt_jitter * (1.0 + clamp(tension, 0.0, 1.0) * 1.4);
  return vec2(p.x + j * scale * band * band + wobble, p.y);
}}

vec3 _sampleDecoded(vec2 p) {{
  return _gradePhosphor(_decodeState(texture(state, fract(p)), p));
}}

vec3 _sampleRuttEtra(vec2 p, vec2 res) {{
  float lines = {_f32(crt.ruttetra_lines)};
  float amount = clamp(crt_ruttetra, -0.18, 0.18);
  float thickness = 1.35;
  float best = 0.0;
  vec3 col = vec3(0.0);
  float k0 = floor(p.y * lines);
  float dir = amount >= 0.0 ? 1.0 : -1.0;
  float margin = 2.5 * thickness / res.y;
  for (int i = 0; i < 24; ++i) {{
    float k = k0 + dir * (1.0 - float(i));
    float yk = (k + 0.5) / lines;
    if (i > 0 && abs(p.y - yk) > abs(amount) + margin) break;
    if (k < 0.0 || k >= lines) continue;
    vec3 s = _sampleDecoded(vec2(p.x, yk));
    float l = _luminance(s);
    float d = (p.y - (yk + amount * l)) * res.y;
    float w = exp(-d * d / (thickness * thickness));
    if (w > best) {{
      best = w;
      col = s;
    }}
  }}
  return mix(col, vec3(0.95, 0.92, 0.85), 0.15) * best;
}}

vec3 _applyYiq(vec2 p) {{
  const mat3 toYIQ = mat3(
    0.299,  0.596,  0.211,
    0.587, -0.274, -0.523,
    0.114, -0.322,  0.312
  );
  const mat3 toRGB = mat3(
    1.0,  1.0,    1.0,
    0.956, -0.272, -1.106,
    0.621, -0.647,  1.703
  );
  vec3 center = _sampleDecoded(p);
  float Y = (toYIQ * center).x;
  float chroma = clamp(crt_chroma, 0.0, 0.08);
  float shift = clamp(crt_shift, -0.04, 0.04);
  if (chroma <= 1e-5 && abs(shift) <= 1e-5) {{
    return center;
  }}
  vec2 iq = vec2(0.0);
  float wsum = 0.0;
  for (int i = -4; i <= 4; ++i) {{
    float w = 1.0 - abs(float(i)) / 5.0;
    vec3 s = toYIQ * _sampleDecoded(p + vec2(float(i) / 4.0 * chroma - shift, 0.0));
    iq += s.yz * w;
    wsum += w;
  }}
  iq /= max(wsum, 1e-5);
  return clamp(toRGB * vec3(Y, iq), 0.0, 1.0);
}}

void main() {{
  vec2 res = vec2(textureSize(state, 0));
  vec2 bent = _barrel(uv, clamp(crt_curvature, 0.0, 0.35));
  vec2 edge = abs(bent - 0.5) * 2.0;
  float inside = 1.0 - smoothstep(0.94, 1.02, max(edge.x, edge.y));
  vec2 jittered = _applyLineJitter(bent, res);

  vec3 signal = _applyYiq(jittered);
  if (abs(crt_ruttetra) > 0.001) {{
    vec3 reCol = _sampleRuttEtra(jittered, res);
    signal = mix(signal, max(signal * 0.45, reCol), clamp(abs(crt_ruttetra) * 8.0, 0.0, 0.85));
  }}

  // Scanlines + subtle phosphor triad grille + curved glass vignette.
  float scan = 1.0 - clamp(crt_scanline, 0.0, 0.75) * (0.5 - 0.5 * cos(bent.y * res.y * 3.14159265));
  float triad = 0.96 + 0.04 * sin(bent.x * res.x * 2.0943951);
  float vig = clamp(1.12 - 0.42 * dot(bent - 0.5, bent - 0.5) * 4.0, 0.38, 1.0);
  vec3 crtRgb = signal * scan * triad * vig * inside * clamp(crt_gain, 0.0, 1.5);

  // Composite map wall/bezel baseTexture (non-emissive tube glass & frame grime).
  vec3 base = texture(baseTexture, uv).rgb;
  float bmix = clamp(crt_base_mix, 0.0, 1.0);
  vec3 outRgb = mix(crtRgb, crtRgb * (0.72 + 0.55 * base) + base * 0.22, bmix);
  outRgb = mix(base * 0.32, outRgb, inside);
  fragColor = vec4(clamp(outRgb, 0.0, 1.0), 1.0);
}}
"""


def export_rd_simtexture(
    name: str = "NRTV_RD",
    *,
    feed: float = 0.0545,
    kill: float = 0.062,
    da: float = 1.0,
    db: float = 0.5,
    resolution: int = 256,
    updaterate: float = 15.0,
    crt: Optional[CRTConfig] = None,
) -> SimTextureBundle:
    """Export HydraPy's Gray-Scott reaction-diffusion (``rd``) to uzdoom-nullrun SimTexture GLSL 330.

    State channels:
      * ``r``: reagent A in ``[0, 1]``
      * ``g``: reagent B in ``[0, 1]``
      * ``b``: slew-limited phosphor trace of B (guarantees photosafe transitions)
      * ``a``: beat-coupled local reaction contrast
    """
    crt_cfg = crt if crt is not None else CRTConfig(palette="amber")
    params = {
        "feed": float(feed),
        "kill": float(kill),
        "da": float(da),
        "db": float(db),
        "beat": 0.0,
        "tension": 0.15,
    }
    params.update(crt_cfg.parameters())

    step = f"""#version 330 core
in vec2 uv;
out vec4 fragColor;
uniform sampler2D previousState;
uniform bool initializing;
uniform float time;
uniform float dt;
uniform int seedCount;
uniform vec4 seeds[32];
uniform int seedChannels[32];
uniform float feed;
uniform float kill;
uniform float da;
uniform float db;
uniform float beat;
uniform float tension;
{_GLSL_HASH_HELPERS}
void main() {{
  if (initializing) {{
    // Deterministic multi-lobe organic Turing seed so the CRT starts alive immediately.
    vec2 p = uv - 0.5;
    float r0 = length(p);
    float r1 = length(uv - vec2(0.28, 0.34));
    float r2 = length(uv - vec2(0.73, 0.64));
    float r3 = length(uv - vec2(0.32, 0.72));
    float ring = smoothstep(0.11, 0.07, abs(r0 - 0.18))
               + smoothstep(0.08, 0.02, r1)
               + smoothstep(0.08, 0.02, r2)
               + smoothstep(0.06, 0.015, r3);
    float grain = _h21(floor(uv * vec2(textureSize(previousState, 0))));
    float B = clamp(ring * 0.42 + step(0.965, grain) * 0.25, 0.0, 0.75);
    float A = clamp(1.0 - B * 0.85, 0.0, 1.0);
    fragColor = vec4(A, B, B * 0.85, 0.0);
    return;
  }}

  vec2 px = 1.0 / vec2(textureSize(previousState, 0));
  vec4 cur = texture(previousState, uv);
  float A = cur.r;
  float B = cur.g;
  if (A + B < 0.001) A = 1.0;

  // HydraPy ops.py exact 9-point isotropic Laplacian (0.2 orthogonal, 0.05 diagonal).
  float lapA = -A;
  float lapB = -B;
  for (int i = -1; i <= 1; ++i) {{
    for (int j = -1; j <= 1; ++j) {{
      if (i == 0 && j == 0) continue;
      float w = (i == 0 || j == 0) ? 0.2 : 0.05;
      vec4 s = texture(previousState, fract(uv + vec2(float(i), float(j)) * px));
      float sa = s.r;
      float sb = s.g;
      if (sa + sb < 0.001) sa = 1.0;
      lapA += w * sa;
      lapB += w * sb;
    }}
  }}

  // Gentle beat & tension coupling inside stable Gray-Scott labyrinth/coral band.
  float swell = sin(beat * 0.78539816) * 0.0018;
  float fEff = clamp(feed + swell + clamp(tension, 0.0, 1.0) * 0.0022, 0.018, 0.085);
  float kEff = clamp(kill - swell * 0.5, 0.042, 0.072);

  float abb = A * B * B;
  float A2 = clamp(A + (clamp(da, 0.2, 1.2) * lapA - abb + fEff * (1.0 - A)), 0.0, 1.0);
  float B2 = clamp(B + (clamp(db, 0.1, 0.8) * lapB + abb - (kEff + fEff) * B), 0.0, 1.0);

  // Periodic circular seed brush (positive adds B reagent, negative clears B).
  int nSeeds = clamp(seedCount, 0, 32);
  for (int i = 0; i < nSeeds; ++i) {{
    vec2 d = abs(uv - seeds[i].xy);
    d = min(d, 1.0 - d);
    float rad = max(seeds[i].z, 0.002);
    float dist = length(d);
    if (dist < rad) {{
      float brush = 1.0 - smoothstep(0.0, rad, dist);
      if (seeds[i].w < 0.0) {{
        B2 = mix(B2, 0.0, brush * min(1.0, -seeds[i].w));
        A2 = mix(A2, 1.0, brush * 0.5);
      }} else {{
        B2 = clamp(B2 + brush * seeds[i].w * 0.55, 0.0, 1.0);
        A2 = clamp(A2 - brush * seeds[i].w * 0.35, 0.0, 1.0);
      }}
    }}
  }}

  // Slew-limited phosphor display channel keeps frame-to-frame luminance strictly photosafe.
  float targetVis = clamp(B2 * 1.95, 0.0, 1.0);
  float vis = clamp(targetVis, cur.b - 0.032, cur.b + 0.032);
  float edge = clamp(abs(lapB) * 3.5, 0.0, 1.0);
  float glow = clamp(mix(cur.a, edge, 0.22), cur.a - 0.025, cur.a + 0.025);
  fragColor = vec4(A2, B2, vis, glow);
}}
"""

    decode = """  float body = clamp(s.b, 0.0, 1.0);
  float rim = clamp(s.a, 0.0, 1.0);
  float v = clamp(body * 0.82 + rim * 0.32, 0.0, 1.0);
  return vec3(v, v * 0.94 + rim * 0.08, v * 0.84 + body * 0.12);"""
    display = crt_display_glsl(decode, crt=crt_cfg)
    return SimTextureBundle(
        name=name,
        kind="rd",
        step=step,
        display=display,
        resolution=resolution,
        updaterate=updaterate,
        parameters=params,
        crt=crt_cfg,
    )


def export_ca_simtexture(
    name: str = "NRTV_CA",
    *,
    mode: Union[str, int] = "star-wars",
    p: float = 0.65,
    flip: float = 0.0012,
    fade: float = 0.92,
    sym: bool = True,
    seed: float = 0.0,
    resolution: int = 256,
    updaterate: float = 15.0,
    crt: Optional[CRTConfig] = None,
) -> SimTextureBundle:
    """Export HydraPy's outer-totalistic / Generations cellular automaton (``ca``) to SimTexture GLSL 330.

    Uses the exact 18-rule table from :mod:`hydrapy.ops_automata`. Rapid discrete flips live in
    ``state.r``, while ``state.g`` and ``state.a`` maintain slew-limited phosphor trails so even
    chaotic Generations rules pass Null Run's 10% regional luminance gate.
    """
    if isinstance(mode, str):
        if mode not in CA_MODES:
            raise ValueError(f"Unknown CA mode {mode!r}; valid modes: {sorted(CA_MODES)}")
        mode_idx = float(CA_MODES[mode])
    else:
        mode_idx = float(int(mode) % len(CA_RULES))

    crt_cfg = crt if crt is not None else CRTConfig(palette="phosphor")
    params = {
        "ca_mode": mode_idx,
        "ca_p": float(p),
        "ca_flip": float(flip),
        "ca_fade": float(fade),
        "ca_sym": 1.0 if sym else 0.0,
        "ca_seed": float(seed),
        "beat": 0.0,
        "tension": 0.15,
    }
    params.update(crt_cfg.parameters())

    step = f"""#version 330 core
in vec2 uv;
out vec4 fragColor;
uniform sampler2D previousState;
uniform bool initializing;
uniform float time;
uniform float dt;
uniform int seedCount;
uniform vec4 seeds[32];
uniform int seedChannels[32];
uniform float ca_mode;
uniform float ca_p;
uniform float ca_flip;
uniform float ca_fade;
uniform float ca_sym;
uniform float ca_seed;
uniform float beat;
uniform float tension;
{_GLSL_HASH_HELPERS}
{_ca_glsl_table()}

void main() {{
  vec2 res = vec2(textureSize(previousState, 0));
  if (initializing) {{
    vec2 cell = floor(uv * res);
    if (ca_sym > 0.5) cell = min(cell, res - 1.0 - cell);
    float d = length(uv - 0.5);
    float h = _h31(vec3(cell, ca_seed * 17.0 + 3.0));
    float alive = (d < 0.28 && h > 0.68) || (abs(d - 0.34) < 0.025 && h > 0.55) ? 1.0 : 0.0;
    fragColor = vec4(alive, alive * 0.45, 0.0, alive * 0.35);
    return;
  }}

  vec2 px = 1.0 / res;
  vec4 rule = _carule(ca_mode);
  float C = rule.z;
  float n = 0.0;
  for (int i = -1; i <= 1; ++i) {{
    for (int j = -1; j <= 1; ++j) {{
      if (i == 0 && j == 0) continue;
      float w = (i == 0 || j == 0) ? 1.0 : 1.0 - rule.w;
      n += w * step(0.9, texture(previousState, fract(uv + vec2(float(i), float(j)) * px)).r);
    }}
  }}

  vec4 cur = texture(previousState, uv);
  float q = floor(cur.r * (C - 1.0) + 0.51);
  bool alive = cur.r > 0.9;
  float nq;
  if (alive) {{
    nq = _cabit(rule.y, n) > 0.5 ? C - 1.0 : C - 2.0;
  }} else if (q > 0.5) {{
    nq = q - 1.0;
  }} else {{
    nq = _cabit(rule.x, n) > 0.5 ? C - 1.0 : 0.0;
  }}

  vec2 cell = floor(uv * res);
  if (ca_sym > 0.5) cell = min(cell, res - 1.0 - cell);
  float tick = mod(floor(time / max(dt, 1e-4) + 0.5), 16384.0) + ca_seed * 17.0;
  float pEff = clamp(ca_p + 0.08 * sin(beat * 1.5707963), 0.1, 1.0);
  float flipEff = clamp(ca_flip + clamp(tension, 0.0, 1.0) * 0.0025, 0.0, 0.05);
  if (_h31(vec3(cell, tick)) >= pEff) nq = q;
  if (_h31(vec3(cell + vec2(517.0, 91.0), tick)) < flipEff) {{
    nq = nq >= C - 1.0 ? 0.0 : C - 1.0;
  }}

  // Periodic circular seed brush: positive seeds live cells, negative clears.
  int nSeeds = clamp(seedCount, 0, 32);
  for (int i = 0; i < nSeeds; ++i) {{
    vec2 d = abs(uv - seeds[i].xy);
    d = min(d, 1.0 - d);
    if (length(d) < max(seeds[i].z, 0.002)) {{
      if (seeds[i].w < 0.0) {{
        nq = 0.0;
      }} else if (_h31(vec3(cell + float(i) * 31.0, tick)) < clamp(seeds[i].w, 0.0, 1.0)) {{
        nq = C - 1.0;
      }}
    }}
  }}

  float r = nq / max(C - 1.0, 1.0);
  float now = step(C - 1.5, nq);
  float targetTrail = max(cur.g * clamp(ca_fade, 0.5, 0.99), now * 0.85 + r * 0.15);
  float trail = clamp(targetTrail, cur.g - 0.032, cur.g + 0.032);
  float age = now > 0.5 ? (alive ? min(cur.b + 1.0 / 48.0, 1.0) : 0.0) : cur.b * 0.9;
  float glow = clamp(mix(cur.a, trail * 0.85 + age * 0.25, 0.20), cur.a - 0.025, cur.a + 0.025);
  fragColor = vec4(r, trail, age, glow);
}}
"""

    decode = """  // Render from slew-limited phosphor trail & age so binary CA flips stay photosafe.
  float v = clamp(s.g * 0.72 + s.a * 0.38, 0.0, 1.0);
  float age = clamp(s.b, 0.0, 1.0);
  return vec3(v * (0.75 + 0.25 * age), v, v * (0.85 + 0.15 * age));"""
    display = crt_display_glsl(decode, crt=crt_cfg)
    return SimTextureBundle(
        name=name,
        kind="ca",
        step=step,
        display=display,
        resolution=resolution,
        updaterate=updaterate,
        parameters=params,
        crt=crt_cfg,
    )


def export_pixel_osc_simtexture(
    name: str = "NRTV_OSC",
    *,
    rate: float = 0.035,
    spread: float = 0.45,
    density: float = 16.0,
    pixel: float = 4.0,
    geometry: int = 0,
    phase: float = 0.137,
    threshold: float = 0.0,
    resolution: int = 256,
    updaterate: float = 15.0,
    crt: Optional[CRTConfig] = None,
) -> SimTextureBundle:
    """Export HydraPy's independent pixel clocks (``pixelOsc``) to SimTexture GLSL 330.

    Preserves the four spatial carrier/detune geometries from :mod:`hydrapy.ops_phase`
    (0 saddle, 1 radial, 2 folded, 3 lattice), adds beat-coupled phase drift and periodic
    ``SimTexture.Seed`` phase ripples in ``state.g``, and slew-limits the visible tube
    intensity in ``state.r`` for Null Run photosafety.
    """
    geom_idx = int(max(0, min(3, geometry)))
    crt_cfg = crt if crt is not None else CRTConfig(palette="cyan")
    params = {
        "osc_rate": float(rate),
        "osc_spread": float(spread),
        "osc_density": float(density),
        "osc_pixel": float(max(1.0, pixel)),
        "osc_geometry": float(geom_idx),
        "osc_phase": float(phase),
        "osc_threshold": float(threshold),
        "beat": 0.0,
        "tension": 0.15,
    }
    params.update(crt_cfg.parameters())

    step = """#version 330 core
in vec2 uv;
out vec4 fragColor;
uniform sampler2D previousState;
uniform bool initializing;
uniform float time;
uniform float dt;
uniform int seedCount;
uniform vec4 seeds[32];
uniform int seedChannels[32];
uniform float osc_rate;
uniform float osc_spread;
uniform float osc_density;
uniform float osc_pixel;
uniform float osc_geometry;
uniform float osc_phase;
uniform float osc_threshold;
uniform float beat;
uniform float tension;

vec2 _carrierDetune(vec2 p, int geom) {
  float x = p.x;
  float y = p.y;
  float xx = x * x;
  float yy = y * y;
  float xy = x * y;
  if (geom <= 0) {
    return vec2(xy + 0.19 * (xx - yy), 0.18 * (xx + yy) + 0.045 * abs(xy));
  } else if (geom == 1) {
    return vec2(sqrt(xx + yy + 0.01) + 0.12 * (xx - yy), 0.24 * (xx + yy) + 0.05 * xy);
  } else if (geom == 2) {
    vec2 a = abs(p);
    return vec2(max(a.x, a.y) + 0.17 * min(a.x, a.y), 0.32 * a.x * a.y + 0.045 * (xx - yy));
  }
  return vec2(xx - yy + 0.075 * sin(6.2831853 * x) * sin(6.2831853 * y), 0.20 * (xx + 0.7 * yy) + 0.06 * xy);
}

void main() {
  vec2 res = vec2(textureSize(previousState, 0));
  float pitch = max(1.0, floor(osc_pixel));
  vec2 p = ((floor(uv * res / pitch) + 0.5) * pitch - res * 0.5) * (2.0 / res.y);
  int geom = int(clamp(floor(osc_geometry + 0.5), 0.0, 3.0));
  vec2 cd = _carrierDetune(p, geom);

  if (initializing) {
    float cyc0 = osc_density * cd.x + osc_phase;
    float w0 = smoothstep(osc_threshold - 0.35, osc_threshold + 0.35, sin(6.2831853 * fract(cyc0)));
    fragColor = vec4(w0 * 0.75, 0.0, 0.5 + 0.5 * sin(6.2831853 * fract(cd.x * 4.0)), w0 * 0.75);
    return;
  }

  vec4 cur = texture(previousState, uv);
  float phaseKick = cur.g * 0.94;
  int nSeeds = clamp(seedCount, 0, 32);
  for (int i = 0; i < nSeeds; ++i) {
    vec2 d = abs(uv - seeds[i].xy);
    d = min(d, 1.0 - d);
    float rad = max(seeds[i].z, 0.002);
    float dist = length(d);
    if (dist < rad) {
      float brush = 1.0 - smoothstep(0.0, rad, dist);
      phaseKick = clamp(phaseKick + seeds[i].w * brush * 0.65, -2.0, 2.0);
    }
  }

  float tEff = time + beat * 0.08;
  float spreadEff = osc_spread * (1.0 + clamp(tension, 0.0, 1.0) * 0.35);
  float cycles = osc_density * cd.x + osc_phase + phaseKick + tEff * (osc_rate + spreadEff * cd.y);
  float wave = sin(6.2831853 * fract(cycles));
  float target = smoothstep(osc_threshold - 0.32, osc_threshold + 0.32, wave);

  // Slew-limited tube brightness guarantees zero rapid regional flashes.
  float luma = clamp(target, cur.r - 0.030, cur.r + 0.030);
  float trail = clamp(mix(cur.a, luma, 0.25), cur.a - 0.025, cur.a + 0.025);
  float carrier = 0.5 + 0.5 * sin(6.2831853 * fract(cd.x * 3.0 + beat * 0.04));
  fragColor = vec4(luma, phaseKick, carrier, trail);
}
"""

    decode = """  float v = clamp(s.r * 0.70 + s.a * 0.30, 0.0, 1.0);
  float c = clamp(s.b, 0.0, 1.0);
  return vec3(v * (0.85 + 0.15 * c), v, v * (0.90 + 0.10 * (1.0 - c)));"""
    display = crt_display_glsl(decode, crt=crt_cfg)
    return SimTextureBundle(
        name=name,
        kind="pixel_osc",
        step=step,
        display=display,
        resolution=resolution,
        updaterate=updaterate,
        parameters=params,
        crt=crt_cfg,
    )


def export_chladni_simtexture(
    name: str = "NRTV_CHLD",
    *,
    mode_n: float = 3.0,
    mode_m: float = 5.0,
    damping: float = 0.962,
    wave_speed: float = 0.18,
    resolution: int = 256,
    updaterate: float = 15.0,
    crt: Optional[CRTConfig] = None,
) -> SimTextureBundle:
    """Export a beat-coupled Chladni standing-wave + damped 2D acoustic tank to SimTexture GLSL 330.

    Matches the Chladni / Aquifer cistern aesthetic: eigenmodes morph continuously over bars via
    ``beat`` and ``tension``, while ``SimTexture.Seed`` injects live radial ripples into the
    2D wave-equation surface.
    """
    crt_cfg = crt if crt is not None else CRTConfig(palette="amber", ruttetra_amount=0.045)
    params = {
        "mode_n": float(mode_n),
        "mode_m": float(mode_m),
        "damping": float(damping),
        "wave_speed": float(wave_speed),
        "beat": 0.0,
        "tension": 0.2,
    }
    params.update(crt_cfg.parameters())

    step = """#version 330 core
in vec2 uv;
out vec4 fragColor;
uniform sampler2D previousState;
uniform bool initializing;
uniform float time;
uniform float dt;
uniform int seedCount;
uniform vec4 seeds[32];
uniform int seedChannels[32];
uniform float mode_n;
uniform float mode_m;
uniform float damping;
uniform float wave_speed;
uniform float beat;
uniform float tension;

float _chladniField(vec2 p, float n, float m, float ph) {
  const float PI = 3.14159265;
  float a = cos(n * PI * p.x + ph) * cos(m * PI * p.y - ph * 0.5);
  float b = cos(m * PI * p.x - ph * 0.5) * cos(n * PI * p.y + ph);
  return 0.5 * (a - b);
}

void main() {
  vec2 centered = uv * 2.0 - 1.0;
  float nEff = clamp(mode_n + 0.65 * sin(beat * 0.19634954) + clamp(tension, 0.0, 1.0) * 1.2, 1.5, 9.0);
  float mEff = clamp(mode_m + 0.75 * cos(beat * 0.13089969) + clamp(tension, 0.0, 1.0) * 1.5, 2.0, 11.0);
  float ph = beat * 0.24 + time * 0.18;

  if (initializing) {
    float c0 = _chladniField(centered, nEff, mEff, ph);
    float nodal0 = 1.0 - smoothstep(0.02, 0.24, abs(c0));
    fragColor = vec4(c0 * 0.25, 0.0, nodal0 * 0.75, 0.5 + 0.5 * c0);
    return;
  }

  vec2 px = 1.0 / vec2(textureSize(previousState, 0));
  vec4 cur = texture(previousState, uv);
  float h = cur.r;
  float v = cur.g;

  // 5-point wave Laplacian on periodic domain.
  float hL = texture(previousState, fract(uv - vec2(px.x, 0.0))).r;
  float hR = texture(previousState, fract(uv + vec2(px.x, 0.0))).r;
  float hD = texture(previousState, fract(uv - vec2(0.0, px.y))).r;
  float hU = texture(previousState, fract(uv + vec2(0.0, px.y))).r;
  float lap = (hL + hR + hD + hU) - 4.0 * h;

  float chladni = _chladniField(centered, nEff, mEff, ph);
  float force = (chladni - h) * 0.035;
  float c2 = clamp(wave_speed, 0.02, 0.24);
  v = (v + lap * c2 + force) * clamp(damping, 0.85, 0.995);
  h = clamp(h + v, -1.5, 1.5);

  // Periodic circular acoustic impacts via SimTexture.Seed().
  int nSeeds = clamp(seedCount, 0, 32);
  for (int i = 0; i < nSeeds; ++i) {
    vec2 d = abs(uv - seeds[i].xy);
    d = min(d, 1.0 - d);
    float rad = max(seeds[i].z, 0.002);
    float dist = length(d);
    if (dist < rad) {
      float brush = 1.0 - smoothstep(0.0, rad, dist);
      if (seeds[i].w < 0.0) {
        h *= 1.0 - brush * min(1.0, -seeds[i].w);
        v *= 1.0 - brush * min(1.0, -seeds[i].w);
      } else {
        v += brush * seeds[i].w * 0.28;
      }
    }
  }

  float combined = chladni * 0.72 + h * 0.48;
  float nodal = 1.0 - smoothstep(0.015, 0.22, abs(combined));
  float ripple = clamp(abs(v) * 2.4, 0.0, 0.45);
  float targetVis = clamp(nodal * 0.82 + ripple * 0.35, 0.0, 1.0);
  float vis = clamp(targetVis, cur.b - 0.028, cur.b + 0.028);
  float contour = clamp(mix(cur.a, 0.5 + 0.5 * clamp(combined, -1.0, 1.0), 0.20), cur.a - 0.025, cur.a + 0.025);
  fragColor = vec4(h, v, vis, contour);
}
"""

    decode = """  float nodal = clamp(s.b, 0.0, 1.0);
  float contour = clamp(s.a, 0.0, 1.0);
  float v = clamp(nodal * 0.84 + contour * 0.22, 0.0, 1.0);
  return vec3(v, v * 0.92 + nodal * 0.08, v * 0.78 + contour * 0.16);"""
    display = crt_display_glsl(decode, crt=crt_cfg)
    return SimTextureBundle(
        name=name,
        kind="chladni",
        step=step,
        display=display,
        resolution=resolution,
        updaterate=updaterate,
        parameters=params,
        crt=crt_cfg,
    )


def export_nca_simtexture(
    model: NCAModel,
    name: str = "NRTV_NCA",
    *,
    rate: float = 0.5,
    seed: float = 0.0,
    resolution: int = 128,
    updaterate: float = 15.0,
    crt: Optional[CRTConfig] = None,
) -> SimTextureBundle:
    """Wrap four-channel ``NCAModel`` SimTexture export with optional ops_video CRT display pass.

    Delegates ``step`` generation to :func:`hydrapy.nca.export_simtexture_glsl` so NCA physics
    remain single-sourced and numerically identical to ``step_np``. When ``crt`` is ``None``,
    uses the raw NCA display pass; when ``crt`` is provided, wraps ``clamp(s.rgb + 0.5, 0, 1)``
    in the CRT display pass.
    """
    raw = export_nca_raw_glsl(model, rate=rate, seed=seed)
    if crt is None:
        return SimTextureBundle(
            name=name,
            kind="nca",
            step=raw["step"],
            display=raw["display"],
            resolution=resolution,
            updaterate=updaterate,
            parameters={},
            crt=None,
        )
    params = {"beat": 0.0, "tension": 0.15}
    params.update(crt.parameters())
    decode = "  return clamp(s.rgb + 0.5, 0.0, 1.0);"
    display = crt_display_glsl(decode, crt=crt)
    return SimTextureBundle(
        name=name,
        kind="nca",
        step=raw["step"],
        display=display,
        resolution=resolution,
        updaterate=updaterate,
        parameters=params,
        crt=crt,
    )


def zscript_tv_driver(
    bundles: Sequence[SimTextureBundle],
    *,
    class_name: str = "NRSimTVDriver",
    seed_on_beat: bool = True,
    seed_bar_beats: int = 4,
    seed_radius: float = 0.08,
    seed_amount: float = 0.65,
) -> str:
    """Emit a clean ZScript 4.14 EventHandler driving SimTexture CRT TVs from NRHeavy.GetBeat().

    Uses only static ``NRHeavy`` and ``SimTexture`` calls (safe under UZDoom's ZScript VM with
    no pointer/REGT_ADDROF constructs). Drives ``beat`` and ``tension`` uniforms continuously
    and optionally triggers bounded periodic ``SimTexture.Seed`` pulses on bar boundaries.
    """
    if not bundles:
        raise ValueError("zscript_tv_driver requires at least one SimTextureBundle")
    if not _IDENT_RE.match(class_name):
        raise ValueError(f"Invalid ZScript class name: {class_name!r}")
    if seed_bar_beats < 1:
        raise ValueError("seed_bar_beats must be >= 1")
    if not (0.0 < seed_radius <= 0.5):
        raise ValueError("seed_radius must be in (0, 0.5]")
    if not (-1.0 <= seed_amount <= 1.0):
        raise ValueError("seed_amount must be in [-1, 1]")

    param_updates: list[str] = []
    seed_updates: list[str] = []
    for idx, b in enumerate(bundles):
        if "beat" in b.parameters:
            param_updates.append(f'        SimTexture.SetParam("{b.name}", "beat", beat);')
        if "tension" in b.parameters:
            param_updates.append(f'        SimTexture.SetParam("{b.name}", "tension", tension);')
        if seed_on_beat:
            seed_updates.append(
                f'            double u{idx} = 0.20 + 0.60 * fract(sin((barIndex + {idx + 1}) * 12.9898) * 43758.5453);'
            )
            seed_updates.append(
                f'            double v{idx} = 0.20 + 0.60 * fract(cos((barIndex + {idx + 1}) * 78.233) * 43758.5453);'
            )
            seed_updates.append(
                f'            SimTexture.Seed("{b.name}", u{idx}, v{idx}, {_f32(seed_radius)}, 0, {_f32(seed_amount)});'
            )

    seed_block = ""
    if seed_on_beat:
        joined_seeds = "\n".join(seed_updates)
        seed_block = f"""
        int barIndex = int(floor(beat / {seed_bar_beats}.0));
        if (playing && barIndex > LastBar)
        {{
            LastBar = barIndex;
{joined_seeds}
        }}"""

    joined_params = "\n".join(param_updates) if param_updates else "        // No beat/tension uniforms declared."
    return f"""version "4.14"

// Generated by hydrapy.simtexture.zscript_tv_driver for uzdoom-nullrun CRT TV screens.
class {class_name} : EventHandler
{{
    int LastBar;
    int LastAttackTic;
    int LastHealth;
    double SmoothedTension;

    static double fract(double x)
    {{
        return x - floor(x);
    }}

    override void WorldLoaded(WorldEvent e)
    {{
        LastBar = -1;
        LastAttackTic = -10000;
        LastHealth = 100;
        SmoothedTension = 0.15;
    }}

    override void WorldTick()
    {{
        double beat = level.time / 35.0;
        bool playing = false;
        if (NRHeavy.IsPlaying())
        {{
            beat = NRHeavy.GetBeat();
            playing = true;
        }}

        double targetTension = 0.15;
        let mo = players[0].mo;
        if (mo != null)
        {{
            if ((players[0].cmd.buttons & BT_ATTACK) || mo.health < LastHealth)
                LastAttackTic = level.time;
            LastHealth = mo.health;
            int sinceAction = level.time - LastAttackTic;
            if (sinceAction >= 0 && sinceAction < 210)
                targetTension = clamp(0.85 - (sinceAction / 210.0) * 0.70, 0.15, 0.85);
        }}
        // Smooth slew so CRT tension modulation never jumps abruptly.
        SmoothedTension += (targetTension - SmoothedTension) * 0.06;
        double tension = SmoothedTension;

{joined_params}{seed_block}
    }}
}}
"""


def write_tv_suite(
    bundles: Sequence[SimTextureBundle],
    output_dir: Union[str, Path],
    *,
    shader_prefix: str = "shaders",
    class_name: str = "NRSimTVDriver",
) -> dict[str, Path]:
    """Write a complete multi-screen Null Run SimTexture CRT TV bundle (shaders, GLDEFS, ZScript, manifest)."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    gldefs_parts: list[str] = []
    manifest_entries: list[dict[str, object]] = []

    for b in bundles:
        paths = b.write(root, shader_prefix=shader_prefix, include_gldefs=False, include_zscript=False)
        written[f"{b.name}_step"] = paths["step"]
        written[f"{b.name}_display"] = paths["display"]
        gldefs_parts.append(b.gldefs(shader_prefix=shader_prefix))
        manifest_entries.append({
            "name": b.name,
            "kind": b.kind,
            "resolution": b.resolution,
            "updaterate": b.updaterate,
            "parameters": b.parameters,
            "step": str(paths["step"].relative_to(root)),
            "display": str(paths["display"].relative_to(root)),
        })

    gldefs_path = root / "GLDEFS.simtv"
    gldefs_path.write_text("\n".join(gldefs_parts), encoding="utf-8")
    written["gldefs"] = gldefs_path

    zscript_path = root / "ZSCRIPT.simtv"
    zscript_path.write_text(zscript_tv_driver(bundles, class_name=class_name), encoding="utf-8")
    written["zscript"] = zscript_path

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"screens": manifest_entries}, indent=2) + "\n", encoding="utf-8")
    written["manifest"] = manifest_path
    return written


def check_photosafe(
    frames: Union[np.ndarray, Sequence[np.ndarray]],
    *,
    fps: float = 15.0,
    max_step: float = 0.10,
) -> dict[str, object]:
    """Run Null Run's exact linearized Rec.709 16x8 regional photosensitivity check.

    Mirrors ``HydraPy_Diffusion-claude/pipeline/scenes/photosafe.py``:
    * Converts sRGB ``[0, 255]`` uint8 (or ``[0, 1]`` float) RGB frames to linearized Rec.709
      relative luminance ``0.2126 R + 0.7152 G + 0.0722 B``.
    * Computes frame-to-frame luminance delta globally and across a ``16x8`` spatial grid.
    * Counts opposite-sign steps ``>= max_step`` occurring within a 1-second sliding window
      (``max(1, int(round(fps)))`` frames) in the same region.
    * Passes iff ``flash_pairs == 0`` and ``max_regional_step < max_step``.
    """
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[-1] < 3 or arr.shape[0] < 2:
        raise ValueError(f"Expected (N>=2, H, W, 3+) frames, got shape {arr.shape}")
    rgb = arr[..., :3].astype(np.float32)
    if arr.dtype == np.uint8 or float(rgb.max()) > 1.5:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lum = lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722

    n, h, w = lum.shape
    if h < 8 or w < 16:
        raise ValueError(f"Frames must be at least 16x8 for regional photosafety check, got {w}x{h}")
    bh, bw = h // 8, w // 16
    global_mean = lum.mean(axis=(1, 2))
    regional = lum[:, : bh * 8, : bw * 16].reshape(n, 8, bh, 16, bw).mean(axis=(2, 4))

    dg = np.diff(global_mean)
    dr = np.diff(regional, axis=0)
    win = max(1, int(round(float(fps))))
    flashes = 0
    for i in range(len(dr)):
        for j in range(i + 1, min(i + win, len(dr))):
            flashes += int(
                np.sum((np.abs(dr[i]) >= max_step) & (np.abs(dr[j]) >= max_step) & (np.sign(dr[i]) != np.sign(dr[j])))
            )

    max_global = float(np.abs(dg).max())
    max_regional = float(np.abs(dr).max())
    regional_exceed = int((np.abs(dr) >= max_step).sum())
    passed = flashes == 0 and max_regional < max_step
    return {
        "passed": passed,
        "frames": int(n),
        "fps": float(fps),
        "max_global_step": max_global,
        "max_regional_step": max_regional,
        "regional_steps_ge_threshold": regional_exceed,
        "flash_pairs_1s": int(flashes),
        "mean_luma": float(global_mean.mean()),
    }


def render_simtexture_frames(
    bundle: SimTextureBundle,
    frames: int = 45,
    *,
    base_image: Optional[np.ndarray] = None,
    param_fn: Optional[Callable[[int, float], Mapping[str, float]]] = None,
    seed_fn: Optional[Callable[[int, float], Sequence[Tuple[float, float, float, int, float]]]] = None,
    ctx=None,
) -> np.ndarray:
    """Execute a ``SimTextureBundle`` headlessly using uzdoom-nullrun's exact OpenGL 330 ABI.

    Requires ``moderngl``. Allocates two ``RGBA32F`` ping-pong state textures, an ``RGBA32F``
    display output texture, and an ``RGBA8`` ``baseTexture``; runs ``initializing=true`` once,
    then steps ``frames`` times with optional per-step parameter overrides and ``SimTexture.Seed``
    events. Returns ``uint8`` RGB frames of shape ``(frames, resolution, resolution, 3)``.
    """
    import moderngl

    if frames < 1:
        raise ValueError("frames must be >= 1")
    owns_ctx = ctx is None
    if owns_ctx:
        ctx = moderngl.create_standalone_context(backend="egl", require=330)

    size = bundle.resolution
    dt = 1.0 / bundle.updaterate
    step_prog = ctx.program(vertex_shader=SIMTEXTURE_VERTEX_GLSL, fragment_shader=bundle.step)
    disp_prog = ctx.program(vertex_shader=SIMTEXTURE_VERTEX_GLSL, fragment_shader=bundle.display)
    step_vao = ctx.vertex_array(step_prog, [])
    disp_vao = ctx.vertex_array(disp_prog, [])

    targets = [ctx.texture((size, size), 4, dtype="f4") for _ in range(2)]
    output_tex = ctx.texture((size, size), 4, dtype="f4")
    for tex in (*targets, output_tex):
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = True
        tex.repeat_y = True

    if base_image is None:
        # Neutral dark-olive CRT glass / grime placeholder texture
        rng = np.random.default_rng(719)
        yy, xx = np.mgrid[:size, :size].astype(np.float32) / float(size)
        grime = 0.22 + 0.04 * np.sin(xx * 18.0) * np.cos(yy * 14.0) + rng.normal(0.0, 0.015, (size, size))
        base_rgba = np.zeros((size, size, 4), dtype=np.uint8)
        base_rgba[..., 0] = np.clip(grime * 0.92 * 255.0, 0, 255).astype(np.uint8)
        base_rgba[..., 1] = np.clip(grime * 1.00 * 255.0, 0, 255).astype(np.uint8)
        base_rgba[..., 2] = np.clip(grime * 0.88 * 255.0, 0, 255).astype(np.uint8)
        base_rgba[..., 3] = 255
    else:
        arr = np.asarray(base_image, dtype=np.uint8)
        if arr.shape[:2] != (size, size):
            raise ValueError(f"base_image must have spatial shape {(size, size)}, got {arr.shape[:2]}")
        if arr.shape[-1] == 3:
            alpha = np.full((size, size, 1), 255, dtype=np.uint8)
            base_rgba = np.concatenate([arr, alpha], axis=-1)
        elif arr.shape[-1] == 4:
            base_rgba = np.ascontiguousarray(arr)
        else:
            raise ValueError(f"base_image must have 3 or 4 channels, got {arr.shape[-1]}")

    base_tex = ctx.texture((size, size), 4, data=base_rgba.tobytes())
    base_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

    fbos = [ctx.framebuffer([t]) for t in targets]
    out_fbo = ctx.framebuffer([output_tex])

    def _apply_uniforms(prog, step_index: int, params: Mapping[str, float]) -> None:
        if "time" in prog:
            prog["time"].value = float(step_index * dt)
        if "dt" in prog:
            prog["dt"].value = float(dt)
        for k, v in params.items():
            if k in prog:
                prog[k].value = float(v)

    def _write_seeds(events: Sequence[Tuple[float, float, float, int, float]]) -> None:
        if len(events) > SIMTEXTURE_MAX_SEEDS:
            raise ValueError(f"At most {SIMTEXTURE_MAX_SEEDS} seeds per step")
        seeds_arr = np.zeros((SIMTEXTURE_MAX_SEEDS, 4), dtype="f4")
        chans_arr = np.zeros(SIMTEXTURE_MAX_SEEDS, dtype="i4")
        for idx, (u, v, radius, channel, amount) in enumerate(events):
            if not (0.0 < radius <= 0.5) or not (0 <= channel <= 3) or abs(amount) > 1.0:
                raise ValueError(f"Invalid SimTexture.Seed event: {(u, v, radius, channel, amount)!r}")
            seeds_arr[idx] = [u - math.floor(u), v - math.floor(v), radius, amount]
            chans_arr[idx] = int(channel)
        if "seedCount" in step_prog:
            step_prog["seedCount"].value = len(events)
        if "seeds" in step_prog:
            step_prog["seeds"].write(seeds_arr.tobytes())
        if "seedChannels" in step_prog:
            step_prog["seedChannels"].write(chans_arr.tobytes())

    try:
        front = 0
        if "previousState" in step_prog:
            step_prog["previousState"].value = 0
        if "state" in disp_prog:
            disp_prog["state"].value = 0
        if "baseTexture" in disp_prog:
            disp_prog["baseTexture"].value = 1

        # Initialization pass (mirrors GLBackend constructor in gl_simtexture.cpp)
        init_params = dict(bundle.parameters)
        _apply_uniforms(step_prog, 0, init_params)
        if "initializing" in step_prog:
            step_prog["initializing"].value = True
        _write_seeds(())
        targets[front].use(location=0)
        fbos[1 - front].use()
        step_vao.render(vertices=3)
        front = 1 - front

        if "initializing" in step_prog:
            step_prog["initializing"].value = False

        rendered = np.empty((frames, size, size, 3), dtype=np.uint8)
        for step_idx in range(frames):
            t_sec = step_idx * dt
            cur_params = dict(bundle.parameters)
            if param_fn is not None:
                cur_params.update(param_fn(step_idx, t_sec))
            events = seed_fn(step_idx, t_sec) if seed_fn is not None else ()

            _apply_uniforms(step_prog, step_idx, cur_params)
            _write_seeds(events)
            targets[front].use(location=0)
            fbos[1 - front].use()
            step_vao.render(vertices=3)
            front = 1 - front

            _apply_uniforms(disp_prog, step_idx + 1, cur_params)
            targets[front].use(location=0)
            base_tex.use(location=1)
            out_fbo.use()
            disp_vao.render(vertices=3)

            raw_f32 = np.frombuffer(output_tex.read(), dtype=np.float32).reshape(size, size, 4)
            # Flip Y so row 0 is screen top (matching PIL / video / photosafe.py conventions).
            rgb_u8 = np.clip(raw_f32[::-1, :, :3] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            rendered[step_idx] = rgb_u8
        return rendered
    finally:
        for obj in (out_fbo, *fbos, step_vao, disp_vao, step_prog, disp_prog, base_tex, output_tex, *targets):
            obj.release()
        if owns_ctx:
            ctx.release()
