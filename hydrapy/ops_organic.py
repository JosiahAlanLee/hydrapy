"""Organic materials: growth, tissue, agate, cells, structural colour.

``grow`` and ``pulse`` animate a Venation. ``tissue`` is light coming through a thickness. ``agate`` and ``cells`` are sources.
``iridesce`` colours an encoded normal map (``normalMap``) by diffraction. See docs/lighting.md for the sources.
"""
from __future__ import annotations

import math

import numpy as np

from .core import Op, register
from .noise import h21, h22, snoise3
from .ops import F, bc

TAU = 6.283185307179586


def _step(a, b, x):
    t = np.clip((x - a) / np.maximum(b - a, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def _np_grow(c, amount, softness, env):
    s = np.maximum(softness, 1e-3)
    age = bc(amount, c) * (1 + s) - c[..., 1]
    on = _step(0.0, 1.0, age / s)
    tip = on * np.exp(-np.maximum(age, 0) / s * 2.0) * (c[..., 2] > 0) * 4 * (bc(amount, c) < 1)
    return np.stack([c[..., 0] * on, np.clip(tip * c[..., 0], 0, 1), c[..., 2] * on, c[..., 3]], -1)


register(Op("grow", "color", [F("amount", 1), F("softness", 0.08)], np=_np_grow,
    doc="Grow a Venation: amount 0 = only the root, 1 = finished. Red = veins so far, green = the glowing tips of the growing front (dark once amount reaches 1), blue = tissue so far.",
    glsl="""
  float s = max(softness, 1e-3), age = amount * (1.0 + s) - _c0.g;
  float on = clamp(age / s, 0.0, 1.0); on = on * on * (3.0 - 2.0 * on);
  float tip = on * exp(-max(age, 0.0) / s * 2.0) * step(1e-6, _c0.b) * 4.0 * (amount < 1.0 ? 1.0 : 0.0);
  return vec4(_c0.r * on, clamp(tip * _c0.r, 0.0, 1.0), _c0.b * on, _c0.a);"""))


def _np_pulse(c, phase, width, count, env):
    x = c[..., 1] * bc(count, c) - bc(phase, c)
    x = x - np.floor(x)                                    # 0 at the head of a pulse, falling behind it
    v = c[..., 0] * np.exp(-x / np.maximum(bc(width, c), 1e-3))
    return np.stack([v, v, v, c[..., 3]], -1)


register(Op("pulse", "color", [F("phase", 0), F("width", 0.15), F("count", 2)], np=_np_pulse,
    doc="Light travelling along the veins of a Venation, away from the roots as phase falls and towards them as it rises: count pulses at a time, each with a sharp head and a tail width long (1 = the gap between pulses). White; colour it afterwards.",
    glsl="""
  float x = fract(_c0.g * count - phase);
  return vec4(vec3(_c0.r * exp(-x / max(width, 1e-3))), _c0.a);"""))


def _np_tissue(c, r, g, b, thickness, env):
    d = np.maximum(c[..., 0] * bc(thickness, c), 0)
    rgb = np.stack([np.clip(bc(v, c), 1e-3, 1) ** d for v in (r, g, b)], -1)
    return np.concatenate([rgb, c[..., 3:]], -1)


register(Op("tissue", "color", [F("r", 0.9), F("g", 0.35), F("b", 0.25), F("thickness", 2)], np=_np_tissue,
    doc="Light through a body (Beer-Lambert): red channel = how thick, r g b = the share of each colour that survives one unit of thickness. Thin parts are pale, thick parts deep and saturated: petals, ears, amber.",
    glsl="float d = max(_c0.r * thickness, 0.0); return vec4(pow(clamp(vec3(r, g, b), 1e-3, 1.0), vec3(d)), _c0.a);"))


# --- agate -------------------------------------------------------------------------------------

def _np_agate(st, scale, bands, roughness, warmth, speed, seed, env):
    asp = env.res[0] / env.res[1]
    p = np.stack([(st[..., 0] - 0.5) * asp, st[..., 1] - 0.5], -1) * bc(scale, st)[..., None]
    h, amp, var, f = np.zeros(st.shape[:2], np.float32), 1.0, 0.0, 1.0
    z = bc(env.time * speed, st)
    for i in range(7):
        h = h + amp * snoise3(np.stack([p[..., 0] * f + bc(seed, st) * 17.3 + i * 5.1, p[..., 1] * f - i * 3.7, z + i * 7.3], -1))
        var = var + amp * amp
        amp, f = amp * roughness, f * 2.0
    h = h / np.sqrt(var)
    x = h * bands
    layer = np.floor(x)
    r = [h21(np.stack([layer + k, bc(seed, st) + 3.0], -1)) for k in (0, 1)]
    t = x - layer
    tone = r[0] + (r[1] - r[0]) * _step(0.72, 1.0, t)
    fine = 0.5 + 0.5 * np.sin(TAU * (x * 5.0 + r[0] * 3.0))
    tone = np.clip(tone * 0.8 + 0.2 * fine * (0.4 + 0.6 * r[0]), 0, 1)
    quartz = _step(0.75, 1.05, h)
    w = np.clip(bc(warmth, st), 0, 1)[..., None]
    dark = np.array([0.10, 0.14, 0.20]) * (1 - w) + np.array([0.24, 0.07, 0.03]) * w
    mid = np.array([0.30, 0.46, 0.56]) * (1 - w) + np.array([0.78, 0.34, 0.12]) * w
    pale = np.array([0.88, 0.93, 0.95]) * (1 - w) + np.array([0.98, 0.88, 0.72]) * w
    k = tone[..., None]
    rgb = np.where(k < 0.5, dark + (mid - dark) * k * 2, mid + (pale - mid) * (k * 2 - 1))
    rgb = rgb + (pale * 1.02 - rgb) * (quartz * 0.85)[..., None]
    return np.concatenate([np.clip(rgb, 0, 1), np.clip(0.5 + 0.3 * h, 0, 1)[..., None]], -1)


register(Op("agate", "src", [F("scale", 1.6), F("bands", 7), F("roughness", 0.42), F("warmth", 0.8), F("speed", 0), F("seed", 0)],
    np=_np_agate,
    doc="Banded agate: the level lines of a random height field, layer on layer. roughness is each octave's strength relative to the last; at 1 every scale counts equally, as in the Gaussian free field, whose level lines are fractal nested loops (CLE4). Polished stone is 0.3-0.5. warmth 0 = blue lace, 1 = carnelian. Alpha holds the height.",
    glsl="""
  vec2 p = (_st - 0.5) * vec2(resolution.x / resolution.y, 1.0) * scale;
  float h = 0.0, amp = 1.0, var = 0.0, f = 1.0;
  for (int i = 0; i < 7; i++) {
    float k = float(i);
    h += amp * _noise(vec3(p.x * f + seed * 17.3 + k * 5.1, p.y * f - k * 3.7, time * speed + k * 7.3));
    var += amp * amp; amp *= roughness; f *= 2.0;
  }
  h /= sqrt(var);
  float x = h * bands, layer = floor(x), t = x - layer;
  float a = _h21(vec2(layer, seed + 3.0)), b = _h21(vec2(layer + 1.0, seed + 3.0));
  float tone = mix(a, b, smoothstep(0.72, 1.0, t));
  float fine = 0.5 + 0.5 * sin(6.283185307 * (x * 5.0 + a * 3.0));
  tone = clamp(tone * 0.8 + 0.2 * fine * (0.4 + 0.6 * a), 0.0, 1.0);
  float w = clamp(warmth, 0.0, 1.0);
  vec3 dark = mix(vec3(0.10, 0.14, 0.20), vec3(0.24, 0.07, 0.03), w), mid = mix(vec3(0.30, 0.46, 0.56), vec3(0.78, 0.34, 0.12), w);
  vec3 pale = mix(vec3(0.88, 0.93, 0.95), vec3(0.98, 0.88, 0.72), w);
  vec3 rgb = tone < 0.5 ? mix(dark, mid, tone * 2.0) : mix(mid, pale, tone * 2.0 - 1.0);
  rgb = mix(rgb, pale * 1.02, smoothstep(0.75, 1.05, h) * 0.85);
  return vec4(clamp(rgb, 0.0, 1.0), clamp(0.5 + 0.3 * h, 0.0, 1.0));"""))


# --- cells -------------------------------------------------------------------------------------

_ROW = math.sqrt(3) / 2


def _np_cells(st, scale, disorder, dome, speed, seed, env):
    asp = env.res[0] / env.res[1]
    p = np.stack([(st[..., 0] - 0.5) * asp, st[..., 1] - 0.5], -1) * bc(scale, st)[..., None]
    base = np.floor(p[..., 1] / _ROW + 0.5)
    d1, d2, ident = np.full(st.shape[:2], 9.0), np.full(st.shape[:2], 9.0), np.zeros(st.shape[:2])
    wob = 0.45 * np.clip(bc(disorder, st), 0, 1)
    for j in (-2, -1, 0, 1, 2):
        row = base + j
        off = 0.5 * np.mod(row, 2.0)
        col0 = np.floor(p[..., 0] - off + 0.5)
        for i in (-2, -1, 0, 1, 2):
            col = col0 + i
            key = np.stack([col + 57.0, row + 113.0 + bc(seed, st) * 7.0], -1)
            turn = TAU * h22(key)[..., 0] + env.time * speed
            r = wob * np.sqrt(h22(key)[..., 1])
            q = np.stack([col + off + r * np.cos(turn), row * _ROW + r * np.sin(turn)], -1) - p
            d = np.sqrt((q * q).sum(-1))
            closer = d < d1
            d2 = np.where(closer, d1, np.minimum(d2, d))
            ident = np.where(closer, h21(key), ident)
            d1 = np.where(closer, d, d1)
    edge = np.clip(d2 - d1, 0, 1)
    bump = np.clip(1 - 1.5 * d1 * d1, 0, 1) * _step(0.0, 0.3, edge)
    k = np.clip(bc(dome, st), 0, 1)
    return np.stack([bump * k + (1 - k) * _step(0.02, 0.12, edge), ident, edge, np.ones_like(d1)], -1)


register(Op("cells", "src", [F("scale", 12), F("disorder", 0.35), F("dome", 1), F("speed", 0.2), F("seed", 0)], np=_np_cells,
    doc="A sheet of cells: scales, epidermis, compound eyes. At disorder 0 the centres form a triangular lattice, the least-energy arrangement for every repulsion that weakens smoothly with distance; disorder 1 is loose tissue. Red = height (dome 1 = pillows, 0 = flat tiles with grooves), green = a random number per cell, blue = distance from the edge.",
    glsl="""
  vec2 p = (_st - 0.5) * vec2(resolution.x / resolution.y, 1.0) * scale;
  const float ROW = 0.8660254038;
  float base = floor(p.y / ROW + 0.5), d1 = 9.0, d2 = 9.0, id = 0.0, wob = 0.45 * clamp(disorder, 0.0, 1.0);
  for (int j = -2; j <= 2; j++) {
    float row = base + float(j), off = 0.5 * mod(row, 2.0), col0 = floor(p.x - off + 0.5);
    for (int i = -2; i <= 2; i++) {
      float col = col0 + float(i);
      vec2 key = vec2(col + 57.0, row + 113.0 + seed * 7.0), rnd = _h22(key);
      float turn = 6.283185307 * rnd.x + time * speed, r = wob * sqrt(rnd.y);
      float d = length(vec2(col + off + r * cos(turn), row * ROW + r * sin(turn)) - p);
      if (d < d1) { d2 = d1; d1 = d; id = _h21(key); } else { d2 = min(d2, d); }
    }
  }
  float edge = clamp(d2 - d1, 0.0, 1.0), bump = clamp(1.0 - 1.5 * d1 * d1, 0.0, 1.0) * smoothstep(0.0, 0.3, edge);
  return vec4(mix(smoothstep(0.02, 0.12, edge), bump, clamp(dome, 0.0, 1.0)), id, edge, 1.0);"""))


# --- structural colour ---------------------------------------------------------------------------

RIDGES = 16
LOW = tuple(k for k in range(RIDGES) if bin(k & (k >> 1)).count("1") % 2)      # Rudin-Shapiro signs that are -1
# eight wavelengths (micrometres) and their share of red, green, blue; each column sums to 1, so a flat spectrum is white
WAVES = np.linspace(0.41, 0.67, 8)
_lobe = lambda c, w: np.exp(-((WAVES - c) / w) ** 2)
_RGB = np.stack([_lobe(0.615, 0.045) + 0.12 * _lobe(0.42, 0.02), _lobe(0.54, 0.042), _lobe(0.455, 0.035)], -1)
WAVE_RGB = _RGB / _RGB.sum(0)


def _pairs():
    """For ridges m apart: how many pairs sit at equal height, at unequal height, and the up/down imbalance of the latter."""
    low = np.array([k in LOW for k in range(RIDGES)], int)
    out = []
    for m in range(1, RIDGES):
        diff = low[:-m] - low[m:]
        out.append((int((diff == 0).sum()), int((diff != 0).sum()), int(diff.sum())))
    return out


PAIRS = _pairs()


def grating(phase, disorder, blur=0.0):
    """Light diffracted by 16 ridges at a phase step per ridge (radians), |sum of exp(i k phase + i height)|^2 / 16.

    Written through the ridges' autocorrelations, so a light of finite size (``blur``: its phase width) is one
    factor per separation. The mean over all phases is 1 whatever the disorder.
    """
    cd, sd, total = np.cos(np.pi * disorder), np.sin(np.pi * disorder), 1.0
    for m, (same, other, lean) in enumerate(PAIRS, 1):
        total = total + np.exp(-(m * blur) ** 2) / 8 * ((same + other * cd) * np.cos(m * phase) + lean * sd * np.sin(m * phase))
    return np.maximum(total, 0)


def _np_iridesce(c, pitch, disorder, azimuth, elevation, turn, spread, gain, env):
    n = c[..., :3] * 2 - 1
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(length > 1e-6, n / np.maximum(length, 1e-6), np.array([0, 0, 1.0]))
    az, el, tn = (bc(v, c) for v in (azimuth, elevation, turn))
    l = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    t = np.stack([np.cos(tn), np.sin(tn), np.zeros_like(tn)], -1)
    t = t - n * (n * t).sum(-1, keepdims=True)
    t = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-6)
    step = TAU * bc(pitch, c)
    u = (t * (l + np.array([0, 0, 1.0]))).sum(-1) * step
    wide, dis = 0.5 * np.abs(bc(spread, c)) * step, np.clip(bc(disorder, c), 0, 1)
    rgb = sum(grating(u / w, dis, wide / w)[..., None] * share for w, share in zip(WAVES, WAVE_RGB))
    lit = np.clip((n * l).sum(-1), 0, 1) * bc(gain, c)
    return np.concatenate([rgb * lit[..., None], c[..., 3:]], -1)


register(Op("iridesce", "color",
    [F("pitch", 0.9), F("disorder", 0.15), F("azimuth", 0.8), F("elevation", 0.7), F("turn", 0), F("spread", 0.15), F("gain", 0.8)],
    np=_np_iridesce,
    doc="Structural colour on an encoded normal map (normalMap): white light diffracted by 16 microscopic ridges, pitch micrometres apart, running across the direction turn. disorder raises some of the ridges by up to half a wave, in the Rudin-Shapiro pattern: 0 is a perfect grating (beetle, compact disc), 1 spreads every colour almost evenly (mother of pearl). spread is the light's angular size in radians: small = sharp spectra, large = soft. The total light is the same at every setting. HDR.",
    glsl_helpers="float _ridges(float p, float q, float cd, float sd) {\n  float s = 1.0;\n" + "".join(
        f"  s += exp(-{float(m * m)} * q * q) * 0.125 * (({float(a)} + {float(b)} * cd) * cos({float(m)} * p) + {float(e)} * sd * sin({float(m)} * p));\n"
        for m, (a, b, e) in enumerate(PAIRS, 1)) + "  return max(s, 0.0);\n}",
    glsl="""
  vec3 n = 2.0 * _c0.rgb - 1.0; n = length(n) > 1e-6 ? normalize(n) : vec3(0.0, 0.0, 1.0);
  vec3 l = vec3(cos(elevation) * cos(azimuth), cos(elevation) * sin(azimuth), sin(elevation)), t = vec3(cos(turn), sin(turn), 0.0);
  t -= n * dot(n, t); t /= max(length(t), 1e-6);
  float stride = 6.283185307 * pitch, u = dot(t, l + vec3(0.0, 0.0, 1.0)) * stride, q = 0.5 * abs(spread) * stride;
  float d = 3.14159265359 * clamp(disorder, 0.0, 1.0), cd = cos(d), sd = sin(d);
  vec3 rgb = vec3(0.0);
""" + "".join(f"  rgb += _ridges(u / {w:.6f}, q / {w:.6f}, cd, sd) * vec3({s[0]:.7f}, {s[1]:.7f}, {s[2]:.7f});\n" for w, s in zip(WAVES, WAVE_RGB)) +
    "  return vec4(rgb * clamp(dot(n, l), 0.0, 1.0) * gain, _c0.a);"))
