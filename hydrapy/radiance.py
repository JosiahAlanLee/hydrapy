"""Radiance: real light for a 2D picture. Lamps glow, bodies cast soft shadows and light soaks through them.

    shape(3, 0.04).scrollX(Lfo(0.1, lo=-0.3, hi=0.3)).color(1, 0.6, 0.2).out(o1)     # what glows
    voronoi(5, 0.1).thresh(0.6).color(0.9, 0.3, 0.35).out(o2)                        # what is in the way
    src(Radiance(light=o1, solid=o2)).out(o3)
    render(o3)

``light`` is a picture of emitters: its colour is the light's colour, its brightness the strength.
``solid`` is a picture of matter: brightness is how dense it is, hue the colour it scatters. ``density`` is the
optical depth across the screen height of a fully bright body, so low values give jelly, petals and wax, and high
ones stone. ``scatter`` is the fraction of light that a body passes on instead of absorbing, ``bounces`` how many
times light may be passed on (each one is a full solve). ``stain`` moves from milk (0: light spreads inside and
takes up the hue) to stained glass (1: light goes straight through and is filtered). ``haze`` is a thin fog
everywhere. Light also enters from outside the frame: ``sky`` / ``sky_low`` (colours seen looking up / down) and a
``sun`` at ``sun_angle`` (radians, pi/2 overhead), softened by ``sun_size``.

``relief`` is a height picture (red channel): surfaces are then lit by the light arriving from each of the four sides, so
coloured lamps model a bump from both flanks. ``ground`` is a picture that the light falls on without being blocked.
``view="field"`` gives the bare light instead, linear and unclamped, for use in a chain
(``src(o1).mult(src(field))``).

The solver is reciprocal holographic radiance cascades (R-HRC), published by Orion Reed in December 2026
(https://orionreed.github.io/radiance/reciprocal-hrc/), which builds on holographic radiance cascades by Freeman,
Sannikov and Margel (arXiv:2505.02041). This implementation was written from the derivation in Don Park's rhrc-ts
(docs/algorithm.md, MIT). Added here: rectangular grids, transmittance per colour, scattering bounces, and light split
by side. There is no noise and nothing accumulates between frames, so any frame can be rendered on its own. The cost
depends on ``size`` (the light grid) and ``bounces`` alone, never on what is in the picture. NumPy, GL and HTML (WebGL2).
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np

from .core import Output
from .noise import h21
from .passes import PassTexture
from .signals import as_signal

CHORD = (0.96043387, 1.3582586)         # chord of a leaf ray with rise 0 and +-1 (Orion Reed's tuned values)
SIDES = ("right", "left", "up", "down")   # where the light comes from, in the order the solver returns it
_GL4 = ((0.0694318442, 0.1739274226), (0.3300094782, 0.3260725774),
        (0.6699905218, 0.3260725774), (0.9305681558, 0.1739274226))   # Gauss-Legendre on (0, 1)
LAMP = 1.5                                # extinction of a fully bright emitter, per grid cell
_PARAMS = ("power", "density", "scatter", "stain", "haze", "air", "sky_power", "sun_angle", "sun_power", "sun_size",
           "depth", "shine", "gloss", "exposure")


def _pow2(n: int) -> int:
    return max(4, 1 << math.ceil(math.log2(max(n, 1))))


@lru_cache(maxsize=16)
def cone_table(n: int) -> tuple:
    """Line measure carried by a ray, per level: arrays of (length + 1) for |rise| = 0..length, length 1, 2 .. n."""
    top = np.zeros(2 * n + 1)
    for i, rise in enumerate(range(-n, n + 1)):
        for side in (-1, 1):
            for u, w in _GL4:
                s = (rise + side * u) / n
                if abs(s) <= 1:
                    top[i] += w / n * (1 - u) / ((1 + s * s) * (CHORD[0] + (CHORD[1] - CHORD[0]) * abs(s)))
    levels, length = [top], n
    while length > 1:
        half, parent = length // 2, levels[-1]
        a = np.arange(-half, half + 1)
        mid = 2 * a + length
        child = parent[mid].copy()
        child[1:] += 0.5 * parent[mid[1:] - 1]
        child[:-1] += 0.5 * parent[mid[:-1] + 1]
        levels.append(child)
        length = half
    return tuple(lev[len(lev) // 2:].astype(np.float32) for lev in reversed(levels))


# ---------------------------------------------------------------------------------------------
# NumPy solver. Rays of a level are stored [slot, block, rise + length]; see docs/lighting.md.
# ---------------------------------------------------------------------------------------------

class _Grid:
    """Index arithmetic for one orientation: ``cols`` columns along the light, ``rows`` across it."""

    def __init__(self, cols: int, rows: int, n: int):
        self.cols, self.rows, self.n = cols, rows, n

    def blocks(self, length):
        return (self.cols + length - 1) // length

    def shape(self, length):
        return self.rows + length, self.blocks(length), 2 * length + 1

    @lru_cache(maxsize=64)
    def coords(self, length):
        """(row, block, rise) of every stored ray, and which of them touch the picture."""
        slot, block, rise = np.meshgrid(*(np.arange(k) for k in self.shape(length)), indexing="ij")
        rise = rise - length
        row = np.where((rise >= 0) & (slot >= self.rows), slot - self.rows - length, slot)
        return row, block, rise, self.touches(rise, row)

    def touches(self, rise, row):
        return (np.minimum(row, row + rise) < self.rows) & (np.maximum(row, row + rise) >= 0)

    def index(self, length, block, rise, row):
        """Flat index of rays; the one past the end stands for empty space."""
        h, b, w = self.shape(length)
        ok = self.touches(rise, row) & (block < b) & (np.abs(rise) <= length)
        slot = np.where(row < 0, row + h, row)
        return np.where(ok, (slot * b + block) * w + rise + length, h * b * w)

    @lru_cache(maxsize=64)
    def up(self, length):
        """For every ray of a level: [(weight, first half, second half)] as index arrays into the level below."""
        row, block, rise, ok = self.coords(length)
        half, out = length // 2, []
        for bend in (-1, 0, 1):
            w = np.where((rise - bend) % 2 == 0, 1.0 if bend == 0 else 0.5, 0.0) * (np.abs(rise - bend) <= length) * ok
            a = (rise - bend) // 2
            out.append((w[..., None].astype(np.float32), self.index(half, 2 * block, a, row),
                        self.index(half, 2 * block + 1, rise - a, row + a)))
        return out

    @lru_cache(maxsize=64)
    def down(self, length):
        """For every ray: is it a first half, and [(weight, cone, sibling, parent)] for its up to three parents."""
        row, block, a, ok = self.coords(length)
        first, cones, out = block % 2 == 0, cone_table(self.n)[int(math.log2(length)) + 1], []
        for bend in (-1, 0, 1):
            rise = 2 * a + bend
            inside = np.abs(rise) <= 2 * length
            w = (1.0 if bend == 0 else 0.5) * inside * ok
            start = np.where(first, row, row - (rise - a))
            sib = self.index(length, np.where(first, block + 1, block - 1), rise - a, np.where(first, row + a, start))
            out.append((w[..., None].astype(np.float32), cones[np.minimum(np.abs(rise), 2 * length)][..., None],
                        sib, self.index(2 * length, block // 2, rise, start), np.clip(rise, -self.n, self.n) + self.n))
        return first[..., None], out


@lru_cache(maxsize=8)
def _grid(cols, rows):
    return _Grid(cols, rows, _pow2(cols))


def _span(sigma, length):
    """Emission gathered per unit emission density over ``length``: (1 - exp(-sigma l)) / sigma."""
    x = sigma * length
    return length * np.where(x < 1e-2, 1 - x * (0.5 - x / 6), -np.expm1(-x) / np.maximum(x, 1e-6))


def _own(sigma, length):
    """A half cell lighting itself, per unit emission density: (l - span) / sigma."""
    x = sigma * length
    return length * length * np.where(x < 2e-2, 0.5 - x * (1 / 6 - x / 24),
                                      (x + np.expm1(-x)) / np.maximum(x * x, 1e-9))


def solve(eta: np.ndarray, sigma: np.ndarray, outside=None) -> np.ndarray:
    """Fluence (light from every direction) at each cell of a picture, split by the side it comes from.

    ``eta``, ``sigma``: (h, w, 3) emission density and extinction per cell, row 0 at the bottom.
    ``outside(dx, dy)``: radiance (..., 3) seen looking out of the picture in a direction, or None for black.
    Returns (4, h, w, 3) in the order right, left, up, down. The sum over sides divided by 2 pi is the mean radiance.
    """
    eta, sigma = np.asarray(eta, np.float32), np.asarray(sigma, np.float32)
    ahead, behind = _solve_along(eta, sigma, outside, False)
    up, down = _solve_along(eta.swapaxes(0, 1), sigma.swapaxes(0, 1), outside, True)
    return np.stack([ahead, behind, up.swapaxes(0, 1), down.swapaxes(0, 1)])


def _solve_along(eta, sigma, outside, vertical):
    rows, cols = eta.shape[:2]
    g, n = _grid(cols, rows), _pow2(cols)
    half = [c / 2 for c in CHORD]
    span = [_span(sigma, h) for h in half]
    zero = np.zeros((1, 3), np.float32)

    # leaves: one column crossed in two halves, in rows (row, row + rise)
    row, block, rise, _ = g.coords(1)
    flat = lambda a: np.concatenate([a.reshape(-1, 3), zero])
    rad = [flat(eta * s) for s in span]                                  # what each half cell emits
    opq = [flat(-np.expm1(-sigma * h)) for h in half]                    # what each half cell stops
    cell = lambda r: np.where((r >= 0) & (r < rows), r * cols + block, rows * cols)
    steep = (np.abs(rise) == 1)[..., None]
    pick = lambda pair, r: np.where(steep, pair[1][cell(r)], pair[0][cell(r)])
    pr, po, qr, qo = pick(rad, row), pick(opq, row), pick(rad, row + rise), pick(opq, row + rise)
    leaf = (qr + (1 - qo) * pr, pr + (1 - po) * qr, po + qo - po * qo)
    store = lambda ray: tuple(np.concatenate([a.reshape(-1, 3), zero]).astype(np.float32) for a in ray)

    # merge up: forward light F, backward light B and opacity O of rays of length 2, 4 .. n/2
    levels, length = {1: store(leaf)}, 2
    while length < n:
        F, B, O = levels[length // 2]
        ray = [0.0, 0.0, 0.0]
        for w, x, y in g.up(length):
            ray[0] = ray[0] + w * (F[y] + (1 - O[y]) * F[x])
            ray[1] = ray[1] + w * (B[x] + (1 - O[x]) * B[y])
            ray[2] = ray[2] + w * (O[x] + O[y] - O[x] * O[y])
        levels[length] = store(ray)
        length *= 2

    # merge down: the transpose. g is the light arriving at a ray's front end, h at its back end
    top = np.zeros((2, 2 * n + 1, 3), np.float32)
    if outside is not None:
        for sign, table in ((1, top[0]), (-1, top[1])):
            r = np.arange(-n, n + 1)
            for side in (-1, 1):
                for u, wt in _GL4:
                    s = (r + side * u) / n
                    m = np.where(np.abs(s) <= 1, wt / n * (1 - u) / ((1 + s * s) * (CHORD[0] + (CHORD[1] - CHORD[0]) * np.abs(s))), 0)
                    d = 1 / np.sqrt(1 + s * s)
                    dx, dy = sign * d, sign * s * d
                    table += (m[..., None] * (outside(dy, dx) if vertical else outside(dx, dy))).astype(np.float32)
    parent, length = None, n // 2
    while length >= 1:
        F, B, O = levels.pop(length)
        first, ways = g.down(length)
        gg, hh = 0.0, 0.0
        for w, cone, sib, par, lines in ways:
            gp, hp = (parent[0][par], parent[1][par]) if parent is not None else (top[0][lines], top[1][lines])
            clear = 1 - O[sib]
            gg = gg + w * np.where(first, cone * B[sib] + clear * gp, gp)
            hh = hh + w * np.where(first, hp, cone * F[sib] + clear * hp)
        parent = [np.concatenate([a.reshape(-1, 3), zero]).astype(np.float32) for a in (gg, hh)]
        length //= 2

    # gather: every cell is the first half of the three leaves leaving it and the second half of three arriving
    r, c = np.mgrid[0:rows, 0:cols]
    ahead, behind = np.zeros((rows, cols, 3), np.float32), np.zeros((rows, cols, 3), np.float32)
    cones = cone_table(n)[0]
    at = lambda a, rr: a[np.where((rr >= 0) & (rr < rows), rr * cols + c, rows * cols)]
    for a in (-1, 0, 1):
        k, cone = abs(a), cones[abs(a)]
        i, j = g.index(1, c, a, r), g.index(1, c, a, r - a)
        own = 2 * cone * _own(sigma, half[k]) * eta
        ahead += span[k] * (cone * at(rad[k], r + a) + (1 - at(opq[k], r + a)) * parent[0][i] + parent[0][j]) + own
        behind += span[k] * (parent[1][i] + cone * at(rad[k], r - a) + (1 - at(opq[k], r - a)) * parent[1][j]) + own
    return ahead, behind


# ---------------------------------------------------------------------------------------------
# GLSL (ES 3.00 and 3.30 core)
# ---------------------------------------------------------------------------------------------

_COMMON = """
uniform sampler2D sigmaT, etaT, rayF, rayB, rayO, coneT;
uniform int N, C, M, LEN, ORI;                    // padded columns, columns, rows, ray length, 1 = light runs upwards
const vec2 HALF = vec2(%.9g, %.9g);

int blocks(int l) { return (C + l - 1) / l; }
int slot(int l, int row) { return row < 0 ? row + M + l : row; }
bool touches(int rise, int row) { return min(row, row + rise) < M && max(row, row + rise) >= 0; }
ivec2 cell(int c, int r) { return ORI == 0 ? ivec2(c, r) : ivec2(r, c); }
float cone(int level, int rise) { return texelFetch(coneT, ivec2(abs(rise), level), 0).r; }
vec3 opacity(vec3 x) { return mix(1.0 - exp(-x), x * (1.0 - x * (0.5 - x / 6.0)), vec3(lessThan(x, vec3(1e-2)))); }
vec3 span(vec3 s, float l) {
  vec3 x = s * l;
  return l * mix((1.0 - exp(-x)) / max(x, 1e-6), 1.0 - x * (0.5 - x / 6.0), vec3(lessThan(x, vec3(1e-2))));
}
vec3 own(vec3 s, float l) {
  vec3 x = s * l;
  return l * l * mix((x + exp(-x) - 1.0) / max(x * x, 1e-9), 0.5 - x * (1.0 / 6.0 - x / 24.0), vec3(lessThan(x, vec3(2e-2))));
}
void halfCell(int c, int r, float l, out vec3 rad, out vec3 opq) {
  rad = opq = vec3(0.0);
  if (r < 0 || r >= M || c >= C) return;
  vec3 s = texelFetch(sigmaT, cell(c, r), 0).rgb;
  rad = texelFetch(etaT, cell(c, r), 0).rgb * span(s, l);
  opq = opacity(s * l);
}
struct Ray { vec3 F, B, O; };
Ray ray(int l, int b, int rise, int row) {        // light leaving the front, the back; opacity end to end
  Ray q = Ray(vec3(0.0), vec3(0.0), vec3(0.0));
  if (b >= blocks(l) || !touches(rise, row)) return q;
  if (l == 1) {
    vec3 pr, po, qr, qo;
    float h = rise == 0 ? HALF.x : HALF.y;
    halfCell(b, row, h, pr, po);
    halfCell(b, row + rise, h, qr, qo);
    return Ray(qr + (1.0 - qo) * pr, pr + (1.0 - po) * qr, po + qo - po * qo);
  }
  ivec2 p = ivec2(b * (2 * l + 1) + rise + l, slot(l, row));
  return Ray(texelFetch(rayF, p, 0).rgb, texelFetch(rayB, p, 0).rgb, texelFetch(rayO, p, 0).rgb);
}
void locate(int l, out int b, out int rise, out int row) {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int w = 2 * l + 1;
  b = p.x / w;
  rise = p.x - b * w - l;
  row = (rise >= 0 && p.y >= M) ? p.y - M - l : p.y;
}
""" % (CHORD[0] / 2, CHORD[1] / 2)

_UP = _COMMON + """
layout(location = 0) out vec4 outF;
layout(location = 1) out vec4 outB;
layout(location = 2) out vec4 outO;
void main() {
  int b, rise, row;
  locate(LEN, b, rise, row);
  outF = outB = outO = vec4(0.0);
  if (!touches(rise, row)) return;
  bool odd = (rise & 1) != 0;
  for (int k = 0; k < 2; k++) {
    int bend = odd ? 2 * k - 1 : 0;
    float w = odd ? 0.5 : 1.0;
    int a = (rise - bend) / 2;
    Ray x = ray(LEN / 2, 2 * b, a, row), y = ray(LEN / 2, 2 * b + 1, rise - a, row + a);
    outF.rgb += w * (y.F + (1.0 - y.O) * x.F);
    outB.rgb += w * (x.B + (1.0 - x.O) * y.B);
    outO.rgb += w * (x.O + y.O - x.O * y.O);
    if (!odd) break;
  }
}
"""

# adjoints are stored times the ray's length, which keeps them clear of the smallest half floats
_DOWN = _COMMON + """
uniform sampler2D upG, upH, outsideT;
uniform int LEVEL;
layout(location = 0) out vec4 outG;
layout(location = 1) out vec4 outH;
void main() {
  int b, a, row;
  locate(LEN, b, a, row);
  outG = outH = vec4(0.0);
  if (!touches(a, row)) return;
  bool first = (b & 1) == 0;
  float scale = float(LEN);
  for (int bend = -1; bend <= 1; bend++) {
    int rise = 2 * a + bend;
    if (abs(rise) > 2 * LEN) continue;
    float w = bend == 0 ? 1.0 : 0.5, k = scale * cone(LEVEL + 1, rise);
    int start = first ? row : row - (rise - a);
    vec3 g, h;
    if (2 * LEN == N) {
      g = scale * texelFetch(outsideT, ivec2(rise + N, 2 * ORI), 0).rgb;
      h = scale * texelFetch(outsideT, ivec2(rise + N, 2 * ORI + 1), 0).rgb;
    } else {
      ivec2 p = ivec2((b / 2) * (4 * LEN + 1) + rise + 2 * LEN, slot(2 * LEN, start));
      g = 0.5 * texelFetch(upG, p, 0).rgb;
      h = 0.5 * texelFetch(upH, p, 0).rgb;
    }
    if (first) {
      Ray y = ray(LEN, b + 1, rise - a, row + a);
      outG.rgb += w * (k * y.B + (1.0 - y.O) * g);
      outH.rgb += w * h;
    } else {
      Ray x = ray(LEN, b - 1, rise - a, start);
      outG.rgb += w * g;
      outH.rgb += w * (k * x.F + (1.0 - x.O) * h);
    }
  }
}
"""

_GATHER = _COMMON + """
uniform sampler2D upG, upH;
layout(location = 0) out vec4 ahead;
layout(location = 1) out vec4 behind;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int c = ORI == 0 ? p.x : p.y, r = ORI == 0 ? p.y : p.x;
  vec3 s = texelFetch(sigmaT, p, 0).rgb, e = texelFetch(etaT, p, 0).rgb;
  ahead = behind = vec4(0.0, 0.0, 0.0, 1.0);
  for (int a = -1; a <= 1; a++) {
    float l = a == 0 ? HALF.x : HALF.y, k = cone(0, a);
    vec3 d = span(s, l), self = 2.0 * k * own(s, l) * e, rad, opq;
    ivec2 i = ivec2(3 * c + a + 1, slot(1, r)), j = ivec2(3 * c + a + 1, slot(1, r - a));
    halfCell(c, r + a, l, rad, opq);
    ahead.rgb += d * (k * rad + (1.0 - opq) * texelFetch(upG, i, 0).rgb + texelFetch(upG, j, 0).rgb) + self;
    halfCell(c, r - a, l, rad, opq);
    behind.rgb += d * (texelFetch(upH, i, 0).rgb + k * rad + (1.0 - opq) * texelFetch(upH, j, 0).rgb) + self;
  }
}
"""


def _vec(c) -> str:
    return "vec3(%s)" % ", ".join(f"{float(v):.6f}" for v in c)


def _outside_glsl(sky, low, sun, n):
    nodes = "".join(f"  add({side}{u:.10f}, {w:.10f});\n" for side in ("", "-") for u, w in _GL4)
    return f"""
uniform float sky_power, sun_angle, sun_power, sun_size;
out vec4 o;
vec3 total = vec3(0.0);
vec3 look(vec2 d) {{
  vec3 c = mix({_vec(low)}, {_vec(sky)}, 0.5 + 0.5 * d.y) * sky_power;
  vec2 s = vec2(cos(sun_angle), sin(sun_angle));
  float w = max(sun_size, {1.2 / n:.8f}), t = atan(d.x * s.y - d.y * s.x, dot(d, s)) / w;
  return c + {_vec(sun)} * sun_power * exp(-t * t) / (1.7724538509 * w);
}}
void add(float u, float weight) {{
  ivec2 p = ivec2(gl_FragCoord.xy);
  float n = {float(n):.1f}, s = (float(p.x) - n + u) / n;
  if (abs(s) > 1.0) return;
  vec2 d = normalize(vec2(1.0, s)) * ((p.y & 1) == 0 ? 1.0 : -1.0);
  total += weight / n * (1.0 - abs(u)) / ((1.0 + s * s) * ({CHORD[0]:.9g} + {CHORD[1] - CHORD[0]:.9g} * abs(s)))
           * look(p.y < 2 ? d : d.yx);
}}
void main() {{
{nodes}  o = vec4(total, 1.0);
}}
"""


_SURFACE = """
vec3 linear(vec3 c) { return pow(clamp(c, 0.0, 1.0), vec3(2.2)); }
vec4 matter(vec4 t) {                             // rgb: hue at full strength (linear), a: how much is there
  vec3 c = clamp(t.rgb, 0.0, 1.0);
  float m = max(c.r, max(c.g, c.b));
  return vec4(linear(c / max(m, 1e-4)), m);
}
"""

_MEDIUM = """
uniform sampler2D light, solid;
uniform float power, density, scatter, stain, haze;
uniform int W, H;
layout(location = 0) out vec4 sigma;
layout(location = 1) out vec4 emit;
layout(location = 2) out vec4 pass_on;
""" + _SURFACE + """
void main() {
  sigma = emit = pass_on = vec4(0.0);
  float body = density / float(H), fog = haze / float(H), st = clamp(stain, 0.0, 1.0);
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    vec2 uv = (gl_FragCoord.xy + vec2(float(i), float(j)) / 3.0) / vec2(float(W), float(H));
    vec4 l = matter(textureLod(light, uv, 0.0)), m = matter(textureLod(solid, uv, 0.0));
    float lamp = %.3f * l.a, clear = 1.0 - min(l.a, 1.0);
    vec3 milk = vec3(body * m.a * (1.0 - st) * clear), glass = 2.0 * body * m.a * st * clear * (1.0 - m.rgb);
    sigma.rgb += (milk + glass + fog + lamp) / 9.0;
    emit.rgb += lamp * power * l.rgb * l.a / 9.0;
    pass_on.rgb += (clamp(scatter, 0.0, 1.0) * milk * m.rgb + 0.9 * fog) / 9.0;
  }
}
""" % LAMP

_SOURCE = """
uniform sampler2D emit, pass_on, s0, s1, s2, s3;
uniform int FIRST;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  o = vec4(texelFetch(emit, p, 0).rgb, 1.0);
  if (FIRST == 0) o.rgb += texelFetch(pass_on, p, 0).rgb / 6.283185307 *
    (texelFetch(s0, p, 0).rgb + texelFetch(s1, p, 0).rgb + texelFetch(s2, p, 0).rgb + texelFetch(s3, p, 0).rgb);
}
"""

_VIEW = """
uniform sampler2D light, solid, ground, relief, sigmaT, s0, s1, s2, s3;
uniform float power, air, depth, shine, gloss, exposure;
uniform vec2 resolution;
uniform int FIELD, GROUND, RELIEF;
out vec4 o;
""" + _SURFACE + """
vec3 film(vec3 x) { return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
float height(vec2 uv) { return textureLod(relief, clamp(uv, 0.5 / resolution, 1.0 - 0.5 / resolution), 0.0).r; }
vec3 lit, glint, n;
void side(sampler2D t, vec2 uv, vec2 from) {
  vec3 c = textureLod(t, uv, 0.0).rgb;
  if (RELIEF == 0) { lit += c; return; }
  vec3 l = vec3(from, 0.5) / 1.118033989, h = normalize(l + vec3(0.0, 0.0, 1.0));
  lit += c * max(dot(n, l) + 0.25, 0.0) / (l.z + 0.25);
  glint += c * pow(max(dot(n, h), 0.0), max(gloss, 1.0));
}
void main() {
  vec2 uv = gl_FragCoord.xy / resolution;
  n = vec3(0.0, 0.0, 1.0);
  if (RELIEF == 1) {
    vec2 e = 1.5 / resolution;
    vec2 g = vec2(height(uv + vec2(e.x, 0.0)) - height(uv - vec2(e.x, 0.0)),
                  height(uv + vec2(0.0, e.y)) - height(uv - vec2(0.0, e.y))) * resolution.y / 3.0;
    n = normalize(vec3(-g * depth, 1.0));
  }
  lit = glint = vec3(0.0);
  side(s0, uv, vec2(1.0, 0.0)); side(s1, uv, vec2(-1.0, 0.0));
  side(s2, uv, vec2(0.0, 1.0)); side(s3, uv, vec2(0.0, -1.0));
  vec3 x = max(textureLod(sigmaT, uv, 0.0).rgb, 1e-4);
  x = x / (1.0 - exp(-x)) / 6.283185307;          // the light entering a dense cell, not its average inside
  lit *= x; glint *= x;
  if (FIELD == 1) { o = vec4(lit * exposure, 1.0); return; }
  vec4 l = matter(textureLod(light, uv, 0.0)), m = matter(textureLod(solid, uv, 0.0));
  vec3 floor_ = GROUND == 1 ? linear(textureLod(ground, uv, 0.0).rgb) : vec3(0.0);
  vec3 c = lit * (mix(floor_, m.rgb, m.a) + air * (1.0 - m.a)) + shine * glint * max(m.a, float(GROUND));
  c += l.rgb * l.a * power;
  vec3 q = fract(vec3(floor(gl_FragCoord.xy), gl_FragCoord.x - 0.5) * 0.1031);      // half a step of dither: dark gradients
  q += dot(q, q.yzx + 33.33);                                                       // stay smooth on an 8-bit screen
  o = vec4(pow(film(c * exposure), vec3(1.0 / 2.2)) + (fract((q.x + q.y) * q.z) - 0.5) / 255.0, 1.0);
}
"""


class Radiance(PassTexture):
    """Light, shadow and scattering for a picture. See the module docstring; every scalar takes a signal."""
    _counter = 0

    def __init__(self, light: Optional[Output] = None, solid: Optional[Output] = None, ground: Optional[Output] = None,
                 relief: Optional[Output] = None, size=(320, 180), bounces: int = 3, power=4.0, density=60.0, scatter=0.9,
                 stain=0.0, haze=0.5, air=0.3, sky=(0.0, 0.0, 0.0), sky_low=None, sky_power=1.0, sun=(0.0, 0.0, 0.0),
                 sun_angle=1.2, sun_power=1.0, sun_size=0.04, depth=0.04, shine=0.3, gloss=40.0, exposure=1.0,
                 view: str = "lit"):
        self.size = (int(size[0]), int(size[1]))
        if min(self.size) < 4 or max(self.size) > 2048:
            raise ValueError("Radiance size must be between 4 and 2048 cells a side")
        if not 1 <= int(bounces) <= 32:
            raise ValueError("Radiance bounces must be in 1..32")
        if view not in ("lit", "field"):
            raise ValueError("Radiance view must be 'lit' or 'field'")
        self.bounces, self.view = int(bounces), view
        self.inputs = {"light": light, "solid": solid, "ground": ground, "relief": relief}
        for k, o in self.inputs.items():
            if o is not None and not isinstance(o, Output):
                raise TypeError(f"Radiance {k} must be an output (o0..o3): draw the picture there first")
        self.sky, self.sun = tuple(map(float, sky)), tuple(map(float, sun))
        self.sky_low = self.sky if sky_low is None else tuple(map(float, sky_low))
        given = locals()
        self.params = {k: as_signal(given[k]) for k in _PARAMS}
        Radiance._counter += 1
        self.name = f"radiance{Radiance._counter}"
        self._seen = self._picture = None

    # -- NumPy --------------------------------------------------------------------
    def outside(self, p: dict, n: int):
        """The radiance seen looking out of the picture, as a function of direction (None if it is all black)."""
        if not any((p["sky_power"] and any(self.sky + self.sky_low), p["sun_power"] and any(self.sun))):
            return None
        sky, low, sun = (np.array(c, np.float64) for c in (self.sky, self.sky_low, self.sun))
        sx, sy, w = math.cos(p["sun_angle"]), math.sin(p["sun_angle"]), max(p["sun_size"], 1.2 / n)

        def look(dx, dy):
            k = (0.5 + 0.5 * dy)[..., None]
            t = np.arctan2(dx * sy - dy * sx, dx * sx + dy * sy) / w
            return (low * (1 - k) + sky * k) * p["sky_power"] + \
                sun * p["sun_power"] * (np.exp(-t * t) / (math.sqrt(math.pi) * w))[..., None]
        return look

    def _pictures(self, env, uv, names):
        return {k: (env.sample(env.texture(self.inputs[k]), np.clip(uv, 1e-6, 1 - 1e-6)) if self.inputs[k] is not None
                    else np.zeros(uv.shape[:2] + (4,), np.float32)) for k in names}

    def field_np(self, env, p: dict):
        """(sides, sigma): fluence per side (4, h, w, 3) and extinction (h, w, 3) on the light grid."""
        w, h = self.size
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        body, fog, st = p["density"] / h, p["haze"] / h, min(max(p["stain"], 0.0), 1.0)
        sigma, emit, on = (np.zeros((h, w, 3), np.float32) for _ in range(3))
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                uv = np.stack([(xs + 0.5 + i / 3) / w, (ys + 0.5 + j / 3) / h], -1).astype(np.float32)
                pic = self._pictures(env, uv, ("light", "solid"))
                (lc, la), (mc, ma) = _matter(pic["light"]), _matter(pic["solid"])
                lamp, clear = LAMP * la, 1 - np.minimum(la, 1)
                milk, glass = body * ma * (1 - st) * clear, 2 * body * ma * st * clear * (1 - mc)
                sigma += (milk + glass + fog + lamp) / 9
                emit += lamp * p["power"] * lc * la / 9
                on += (min(max(p["scatter"], 0.0), 1.0) * milk * mc + 0.9 * fog) / 9
        look = [self.outside(p, _pow2(k)) for k in (w, h)]
        sides = None
        for _ in range(self.bounces):
            eta = emit if sides is None else emit + on * sides.sum(0) / (2 * math.pi)
            a = _solve_along(eta, sigma, look[0], False)
            b = _solve_along(eta.swapaxes(0, 1), sigma.swapaxes(0, 1), look[1], True)
            sides = np.stack([*a, *(x.swapaxes(0, 1) for x in b)])
        return sides, sigma

    def advance_np(self, env, t: float) -> np.ndarray:
        key = (env.ctx.frame, env.ctx.time, env.w, env.h)
        if self._seen == key:
            return self._picture
        p = self.values(env.ctx)
        sides, sigma = self.field_np(env, p)
        uv = env.base_st
        up = lambda a: _clamped(a, uv)
        x = np.maximum(up(sigma), 1e-4)
        x = x / -np.expm1(-x) / (2 * math.pi)
        lit, glint = 0.0, 0.0
        if self.inputs["relief"] is not None:
            e = 1.5 / env.res
            hgt = lambda dx, dy: self._pictures(env, np.clip(uv + np.array([dx * e[0], dy * e[1]], np.float32), e / 3, 1 - e / 3),
                                                ("relief",))["relief"][..., 0]
            gx, gy = ((hgt(1, 0) - hgt(-1, 0)) * env.res[1] / 3, (hgt(0, 1) - hgt(0, -1)) * env.res[1] / 3)
            n = np.stack([-gx * p["depth"], -gy * p["depth"], np.ones_like(gx)], -1)
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
        for s, d in zip(sides, ((1, 0), (-1, 0), (0, 1), (0, -1))):
            c = up(s)
            if self.inputs["relief"] is None:
                lit = lit + c
                continue
            l = np.array([d[0], d[1], 0.5]) / 1.118033989
            half = l + np.array([0, 0, 1.0])
            half /= np.linalg.norm(half)
            lit = lit + c * (np.maximum(n @ l + 0.25, 0) / (l[2] + 0.25))[..., None]
            glint = glint + c * (np.maximum(n @ half, 0) ** max(p["gloss"], 1.0))[..., None]
        lit, glint = lit * x, glint * x
        if self.view == "field":
            rgb = lit * p["exposure"]
        else:
            pic = self._pictures(env, uv, ("light", "solid", "ground"))
            (lc, la), (mc, ma) = _matter(pic["light"]), _matter(pic["solid"])
            on_ground = self.inputs["ground"] is not None
            floor = np.clip(pic["ground"][..., :3], 0, 1) ** 2.2
            c = lit * (floor * (1 - ma) + mc * ma + p["air"] * (1 - ma)) + p["shine"] * glint * (1.0 if on_ground else ma)
            c = np.maximum((c + lc * la * p["power"]) * p["exposure"], 0)
            rgb = np.clip(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14), 0, 1) ** (1 / 2.2)
            grain = h21(np.stack(np.meshgrid(np.arange(rgb.shape[1]), np.arange(rgb.shape[0])), -1).astype(np.float32))
            rgb = rgb + (grain[..., None] - 0.5) / 255
        self._seen = key
        self._picture = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,))], -1).astype(np.float32)
        return self._picture

    # -- GPU ------------------------------------------------------------------------
    def plan(self) -> dict:
        W, H = self.size
        axes = [(W, H, _pow2(W)), (H, W, _pow2(H))]                       # columns, rows, padded columns
        big = max(n for _, _, n in axes)
        ray = lambda c, m, l: ((c + l - 1) // l * (2 * l + 1), m + l)     # texture size of a level of rays
        targets = {"medium": {"w": W, "h": H, "n": 3, "linear": True}, "eta": {"w": W, "h": H, "n": 1},
                   "sides0": {"w": W, "h": H, "n": 2, "linear": True}, "sides1": {"w": W, "h": H, "n": 2, "linear": True},
                   "view": {"frame": True, "n": 1}}
        programs = {"medium": _MEDIUM, "source": _SOURCE, "up": _UP, "down": _DOWN, "gather": _GATHER, "view": _VIEW}
        tables = {}
        both = lambda l: [ray(c, m, l) for c, m, n in axes if l < n]
        length = 2
        while length < big:
            s = both(length)
            targets[f"ray{length}"] = {"w": max(a for a, _ in s), "h": max(b for _, b in s), "n": 3}
            length *= 2
        s, length = both(1), 2
        while length < big:
            s, length = s + both(length), length * 2
        for k in (0, 1):
            targets[f"adj{k}"] = {"w": max(a for a, _ in s), "h": max(b for _, b in s), "n": 2}
        passes = [{"prog": "medium", "out": "medium", "ints": {"W": W, "H": H}, "tex": {"light": "@light", "solid": "@solid"}}]
        for axis, (_, _, n) in enumerate(axes):
            if f"outside{n}" not in targets:
                targets[f"outside{n}"] = {"w": 2 * n + 1, "h": 4, "n": 1}
                programs[f"outside{n}"] = _outside_glsl(self.sky, self.sky_low, self.sun, n)
                passes.append({"prog": f"outside{n}", "out": f"outside{n}", "ints": {}, "tex": {}})
                levels = cone_table(n)
                tables[f"cone{n}"] = {"w": n + 1, "h": len(levels),
                                      "data": [float(f"{v:.8g}") for lev in levels for v in [*lev, *[0.0] * (n + 1 - len(lev))]]}
        sides = {"s0": "sides0:0", "s1": "sides0:1", "s2": "sides1:0", "s3": "sides1:1"}
        # WebGL checks every sampler a program declares, used or not, so spare ones are parked on a texture that
        # none of these passes writes
        medium = {"sigmaT": "medium:0", **{k: "eta:0" for k in ("etaT", "rayF", "rayB", "rayO", "coneT")}}
        spare = {k: "eta:0" for k in ("upG", "upH", "outsideT")}
        for bounce in range(self.bounces):
            passes.append({"prog": "source", "out": "eta", "ints": {"FIRST": int(bounce == 0)},
                           "tex": {"emit": "medium:1", "pass_on": "medium:2", **sides}})
            for axis, (c, m, n) in enumerate(axes):
                base = {"N": n, "C": c, "M": m, "ORI": axis}
                rays = lambda l: ({"rayF": f"ray{l}:0", "rayB": f"ray{l}:1", "rayO": f"ray{l}:2"} if l > 1 else {})
                length = 2
                while length < n:
                    passes.append({"prog": "up", "out": f"ray{length}", "ints": {**base, "LEN": length},
                                   "vp": list(ray(c, m, length)), "tex": {**medium, **rays(length // 2)}})
                    length *= 2
                length, k = n // 2, 0
                while length >= 1:
                    up = {"upG": f"adj{1 - k}:0", "upH": f"adj{1 - k}:1"} if 2 * length < n else {"outsideT": f"outside{n}:0"}
                    passes.append({"prog": "down", "out": f"adj{k}", "ints": {**base, "LEN": length, "LEVEL": int(math.log2(length))},
                                   "vp": list(ray(c, m, length)),
                                   "tex": {**medium, **spare, "coneT": f"#cone{n}", **rays(length), **up}})
                    length, k = length // 2, 1 - k
                passes.append({"prog": "gather", "out": f"sides{axis}", "ints": {**base, "LEN": 1},
                               "tex": {**medium, "coneT": f"#cone{n}", "upG": f"adj{1 - k}:0", "upH": f"adj{1 - k}:1"}})
        passes.append({"prog": "view", "out": "view",
                       "ints": {"FIELD": int(self.view == "field"), "GROUND": int(self.inputs["ground"] is not None),
                                "RELIEF": int(self.inputs["relief"] is not None)},
                       "tex": {"light": "@light", "solid": "@solid", "ground": "@ground", "relief": "@relief",
                               "sigmaT": "medium:0", **sides}})
        return {"targets": targets, "tables": tables, "programs": programs, "passes": passes}


def _matter(rgba):
    c = np.clip(rgba[..., :3], 0, 1)
    m = c.max(-1, keepdims=True)
    return (c / np.maximum(m, 1e-4)) ** 2.2, m


def _clamped(a, uv):
    """Bilinear sampling with the edges held, as a clamped linear texture."""
    h, w = a.shape[:2]
    x, y = np.clip(uv[..., 0] * w - 0.5, 0, w - 1), np.clip(uv[..., 1] * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[..., None].astype(np.float32), (y - y0)[..., None].astype(np.float32)
    return (a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy
