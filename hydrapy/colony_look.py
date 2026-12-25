"""How a Colony is drawn: which cell owns a pixel, then that cell's anatomy. GLSL and NumPy, line for line.

Cells are discs that flatten against each other (a power diagram). A coarse pass stores the three likeliest owners at
each grid point; the picture then compares just the owners stored around each pixel, so edges are exact at any size.
"""
from __future__ import annotations

import math

import numpy as np

from .colony import KEYS
from .noise import h11, h21

TAU = 6.283185307179586
SWELL = {"plant": 1.18, "spawn": 1.0, "coral": 1.06}     # drawn radius over simulated radius
GLOW = {"plant": (1.0, 0.78, 0.36), "spawn": (0.45, 0.85, 1.0), "coral": (0.35, 1.0, 0.72)}

# ---------------------------------------------------------------------------------------------
# GLSL
# ---------------------------------------------------------------------------------------------

_CELL = """
uniform sampler2D cellsT;
uniform float clock;
uniform int COUNT, MOMENTS;
struct Cell { vec2 p; float r, angle, kind, health, stage, glow; };
Cell cell(int i) {
  float k = clamp(clock * %.1f, 0.0, float(MOMENTS) - 1.001);
  int a = int(k);
  float f = k - float(a);
  vec4 u = mix(texelFetch(cellsT, ivec2(2 * i, a), 0), texelFetch(cellsT, ivec2(2 * i, a + 1), 0), f);
  vec4 v0 = texelFetch(cellsT, ivec2(2 * i + 1, a), 0), v1 = texelFetch(cellsT, ivec2(2 * i + 1, a + 1), 0);
  // a stage that falls (a cell has just divided) jumps instead of running backwards
  return Cell(u.xy, u.z * SWELL, u.w, v0.x, mix(v0.y, v1.y, f), v1.z < v0.z - 0.3 ? v0.z : mix(v0.z, v1.z, f), mix(v0.w, v1.w, f));
}
float score(Cell c, vec2 p) {                         // lowest owns the pixel
  if (c.r < 1e-4) return 1e6;
  vec2 d = p - c.p;
  float s = dot(d, d) - c.r * c.r;
  return SWIMMERS == 1 && c.kind == 2.0 ? (s < 0.0 ? s - 10.0 : 1e6) : s;
}
""" % KEYS


def _head(world):
    return f"#define SWELL {SWELL[world]:.4f}\n#define SWIMMERS {int(world == 'spawn')}\n"


def ids_glsl(world):
    return _aspect(_head(world) + _CELL + """
uniform vec2 resolution;
out vec4 o;
void main() {
  vec2 p = (gl_FragCoord.xy / resolution - 0.5) * vec2(ASPECT.x / ASPECT.y, 1.0);
  vec3 best = vec3(1e5), id = vec3(-1.0);
  for (int i = 0; i < COUNT; i++) {
    float s = score(cell(i), p), n = float(i);
    if (s < best.x) { best = vec3(s, best.xy); id = vec3(n, id.xy); }
    else if (s < best.y) { best = vec3(best.x, s, best.y); id = vec3(id.x, n, id.y); }
    else if (s < best.z) { best.z = s; id.z = n; }
  }
  o = vec4(id, 1.0);
}
""")


_LOOK = """
uniform sampler2D idsT;
uniform vec2 resolution;
uniform float time, stress;
uniform int VIEW;
out vec4 o;
const float TAU = 6.283185307;
float h11(float p) { p = fract(p * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
float h21(vec2 p) { vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float vnoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y);
}
float ring(float x, float at, float w) { x = (x - at) / w; return exp(-x * x); }
"""

_ANATOMY = {
"plant": """
vec4 anatomy(Cell c, vec2 q, float W, float h) {      // q: place in the cell, axis along x; W: distance to its edge; both in radii
  float D = length(q), ph = c.stage, st = clamp(stress, 0.0, 1.0);
  vec3 wall = vec3(.86, .88, .62);
  float shrink = st * (.16 + .20 * h) * (.7 + .6 * vnoise(q * 2.5 + h * 40.0));
  float w2 = W - .11 - shrink, body = smoothstep(0.0, .035, w2);
  vec3 col = mix(vec3(.36, .58, .20), vec3(.55, .72, .26), h);
  col = mix(col, vec3(.66, .84, .58), .75 * smoothstep(.14, .30, w2));
  float turn = h > .5 ? 1.0 : -1.0, k = 10.0;
  float th = atan(q.y, q.x) / TAU + .5 + time * .018 * turn * (1.0 - st);
  vec2 g = vec2((fract(th * k) - .5) / k * TAU * max(D, .2), w2 - .105);
  float green = 1.0 - smoothstep(.070, .092, length(g * vec2(.8, 1.15)));
  float s = .36 * smoothstep(.25, .75, ph);
  vec2 off = .20 * vec2(cos(h * TAU), sin(h * TAU)) * (1.0 - smoothstep(0.0, .3, ph));
  float dn = min(length(q - off - vec2(s, 0)), length(q - off + vec2(s, 0)));
  float nuc = 1.0 - smoothstep(.150, .175, dn);
  float hgt = .30 + .45 * smoothstep(0.0, .5, w2);
  if (c.kind == 1.0) {                                // a pore between two guard cells, open while there is water
    float ell = length(q / vec2(.74, .56)), pore = length(q / vec2(.40, .03 + .17 * (1.0 - st)));
    float guard = 1.0 - smoothstep(.96, 1.0, ell);
    float seam = (1.0 - smoothstep(.015, .035, abs(q.y))) * step(.38, abs(q.x));
    float spots = smoothstep(.52, .62, vnoise(q * 9.0 + h * 60.0));
    vec3 gc = mix(vec3(.22, .46, .16), vec3(.10, .32, .08), spots);
    gc = mix(gc, wall * .9, max(seam, ring(pore, 1.12, .14)));
    gc = mix(gc, vec3(.02, .05, .03), 1.0 - smoothstep(.9, 1.05, pore));
    col = mix(mix(col, vec3(.62, .80, .50), .5), gc, guard);
    hgt = mix(hgt * .8, .95 * sqrt(max(1.0 - ell * ell * .8, 0.0)) * smoothstep(.8, 1.4, pore), guard);
    body = max(body, guard);
  } else {
    col = mix(col, vec3(.10, .36, .08), green);
    col = mix(col, vec3(.90, .66, .50), nuc * .9);
    col = mix(col, vec3(.55, .38, .30), 1.0 - smoothstep(.045, .065, dn));
    hgt += .12 * green + .18 * nuc;
  }
  float plate = smoothstep(.65, 1.0, ph) * (1.0 - smoothstep(.03, .06, abs(q.x))) * step(.001, ph);
  col = mix(col, wall, plate);
  col = mix(vec3(.16, .20, .11), col, body);
  hgt = mix(.12, hgt, body);
  float dead = c.kind == 2.0 ? 1.0 - c.health : 0.0;
  col = mix(col, vec3(.36, .23, .11) * (.6 + .7 * vnoise(q * 5.0 + h * 90.0)), dead * .92);
  hgt = mix(hgt, .10, dead);
  float edge = 1.0 - smoothstep(.075, .11, W);
  col = mix(col, mix(wall, vec3(.50, .38, .22), dead * .7), edge);
  hgt = mix(hgt, .72, edge);
  return vec4(col, hgt);
}
""",
"spawn": """
float swimmer(vec2 q, float grown, float act, float h) {     // distance to a tadpole, head towards +x
  float back = max(-q.x - .02, 0.0);
  q.y += .20 * act * sin(7.0 * back - time * (7.0 + 3.0 * h) + h * TAU) * back * 1.6;
  float head = length((q - vec2(.16, 0)) / vec2(1.25, 1.0)) - .235;
  float len = .08 + .74 * grown, t = clamp(back / len, 0.0, 1.0);
  float tail = max(abs(q.y) - .135 * (1.0 - t) * (1.0 - .35 * sin(t * 3.14159)), max(q.x - .1, back - len));
  return min(head, tail);
}
vec4 anatomy(Cell c, vec2 q, float W, float h) {
  float D = length(q), ph = c.stage;
  if (c.kind == 2.0) {
    float d = swimmer(q, 1.0, .85, h);
    float in_ = 1.0 - smoothstep(-.012, .012, d);
    vec3 col = mix(vec3(.30, .23, .15), vec3(.52, .42, .26), smoothstep(-.10, 0.0, d));
    col = mix(col, vec3(.80, .68, .38), .55 * smoothstep(.55, .8, vnoise(q * 16.0 + h * 30.0)));
    float eye = min(length(q - vec2(.26, .125)), length(q - vec2(.26, -.125)));
    col = mix(col, vec3(.85, .70, .30), 1.0 - smoothstep(.045, .055, eye));
    col = mix(col, vec3(.02), 1.0 - smoothstep(.026, .036, eye));
    return vec4(col, in_ > .01 ? (.35 + .6 * smoothstep(0.0, .22, -d)) * in_ : -1.0);
  }
  float gone = c.kind == 3.0 ? c.health : 1.0;
  vec3 jelly = vec3(.17, .23, .25) + vec3(.34, .42, .42) * ring(W, .05, .035) + vec3(.13, .17, .18) * ring(D, .64, .03);
  jelly += vec3(.10, .12, .12) * smoothstep(.72, .9, vnoise(q * 3.0 + h * 50.0 + time * .05));
  jelly *= .35 + .65 * gone;
  float hgt = .45 * sqrt(clamp(W * 1.6, 0.0, 1.0)) * (.4 + .6 * gone);
  if (c.kind == 3.0) return vec4(jelly, hgt);
  float t = smoothstep(.55, .85, ph), rot = 3.14159 * t * (h - .5) + .25 * t * sin(time * (.7 + h) + h * 40.0);
  vec2 e = mat2(cos(rot), sin(rot), -sin(rot), cos(rot)) * q;
  float ball = length(e * vec2(1.0 - .22 * smoothstep(.42, .6, ph), 1.0)) - .40;
  float d = mix(ball, swimmer(e / .92, smoothstep(.6, 1.0, ph), .5 * smoothstep(.8, 1.0, ph), h) * .92, t);
  float in_ = 1.0 - smoothstep(-.012, .012, d);
  vec3 col = mix(vec3(.20, .14, .10), vec3(.66, .58, .42), smoothstep(-.05, .30, -e.y - .12 + .12 * t) * (1.0 - .7 * t));
  // cleavage: 1, 2, 4 .. 64 cells on the visible side of the ball
  float cleft = 0.0, many = exp2(min(floor(ph / .065), 6.0));
  if (ph < .5 && many > 1.0) {
    float d1 = 9.0, d2 = 9.0;
    for (int i = 0; i < 64; i++) {
      float n = float(i);
      if (n >= many) break;
      float a = n * 2.39996 + h * TAU, r = many < 5.0 ? .22 : .40 * sqrt((n + .5) / many);
      if (many < 3.0) a = h * TAU + n * 3.14159;
      else if (many < 5.0) a = h * TAU + n * 1.570796;
      float x = length(e - r * vec2(cos(a), sin(a)));
      if (x < d1) { d2 = d1; d1 = x; } else d2 = min(d2, x);
    }
    cleft = (1.0 - smoothstep(.0, .055, d2 - d1)) * (1.0 - smoothstep(.38, .5, ph));
  }
  float groove = ring(ph, .52, .06) * (1.0 - smoothstep(.02, .06, abs(e.y))) * step(abs(e.x), .32);
  col *= 1.0 - .65 * max(cleft, groove);
  float lump = .55 + .45 * smoothstep(0.0, .3, -d) - .30 * max(cleft, groove);
  if (c.kind == 1.0) {
    float fuzz = vnoise(vec2(atan(q.y, q.x) * 9.0, D * 7.0 - time * .05) + h * 30.0);
    in_ = 1.0 - smoothstep(.36, .60, D - .26 * fuzz);
    col = mix(vec3(.62, .60, .54), vec3(.88, .87, .82), fuzz);
    lump = .4 + .4 * fuzz;
  }
  return vec4(mix(jelly, col, in_), mix(hgt, lump, in_));
}
""",
"coral": """
vec4 anatomy(Cell c, vec2 q, float W, float h) {
  float D = length(q), th = atan(q.y, q.x) / TAU + .5, fam = c.stage;
  vec3 col = mix(mix(vec3(.93, .34, .30), vec3(.97, .62, .36), smoothstep(.0, .5, fam)), vec3(.72, .36, .66), smoothstep(.55, .9, fam));
  col *= .82 + .3 * h;
  if (c.kind == 1.0) col = mix(col, vec3(1.0, .93, .80), .65);
  float septa = .5 + .5 * cos(TAU * 12.0 * th), cup = smoothstep(.16, .42, D) * (1.0 - smoothstep(.66, .92, D));
  float bright = septa * cup;
  float white = 1.0 - c.health * (c.kind == 2.0 || c.kind == 3.0 ? 1.0 : 1.0);
  col = mix(col, vec3(.95, .93, .87), clamp(white, 0.0, 1.0));
  col = mix(col, min(col * 1.35 + .05, 1.0), bright);
  col *= 1.0 - .55 * (1.0 - smoothstep(.08, .22, D));
  float k = 12.0, sway = .52 + .10 * sin(time * 1.4 + h * TAU + floor(th * k) * 1.7);
  float arm = 1.0 - smoothstep(.055, .095, length(vec2((fract(th * k) - .5) / k * TAU * D, D - sway)));
  arm *= c.health;
  col = mix(col, vec3(.78, 1.0, .80), arm * .8);
  float hgt = .25 + .5 * sqrt(max(1.0 - .85 * D * D, 0.0)) + .14 * bright + .15 * arm - .25 * (1.0 - smoothstep(.06, .2, D));
  if (c.kind == 3.0) {
    float a = 1.0 - c.health, turf = vnoise(q * 6.0 + h * 50.0 + vec2(.25 * sin(time + h * 9.0), 0.0));
    col = mix(col, mix(vec3(.10, .17, .06), vec3(.40, .50, .16), turf), a);
    hgt = mix(hgt, .3 + .5 * turf, a);
  }
  hgt *= smoothstep(-.02, .14, W);
  col *= .55 + .45 * smoothstep(0.0, .12, W);
  return vec4(col, hgt);
}
"""}

_MAIN = """
void main() {
  vec2 grid = vec2(textureSize(idsT, 0)), uv = gl_FragCoord.xy / resolution;
  vec2 p = (uv - 0.5) * vec2(ASPECT.x / ASPECT.y, 1.0);
  ivec2 at = ivec2(floor(uv * grid - 0.5));
  float s1 = 1e5, s2 = 1e5, s3 = 1e5; int i1 = -1, i2 = -1, i3 = -1;
  for (int k = 0; k < 4; k++) {
    vec3 ids = texelFetch(idsT, clamp(at + ivec2(k & 1, k >> 1), ivec2(0), ivec2(grid) - 1), 0).rgb;
    for (int j = 0; j < 3; j++) {
      int i = int(ids[j] + 0.5 * sign(ids[j] + 0.5));
      if (i < 0 || i == i1 || i == i2 || i == i3) continue;
      float s = score(cell(i), p);
      if (s < s1) { s3 = s2; i3 = i2; s2 = s1; i2 = i1; s1 = s; i1 = i; }
      else if (s < s2) { s3 = s2; i3 = i2; s2 = s; i2 = i; }
      else if (s < s3) { s3 = s; i3 = i; }
    }
  }
  o = vec4(0.0, 0.0, 0.0, VIEW == 0 ? 0.0 : 1.0);
  for (int layer = 0; layer < 2; layer++) {           // a swimmer first, then whatever it swims over
    if (i1 < 0 || s1 > 0.0) return;
    Cell c = cell(i1);
    float w = c.r - length(p - c.p), h = h11(float(i1) + 1.0);
    if (i2 >= 0 && s1 > -5.0) { Cell e = cell(i2); w = min(w, (s2 - s1) / (2.0 * max(length(e.p - c.p), 1e-4))); }
    vec2 d = (p - c.p) / c.r;
    vec2 q = vec2(cos(c.angle) * d.x + sin(c.angle) * d.y, cos(c.angle) * d.y - sin(c.angle) * d.x);
    float W = w / c.r;
    vec4 a = anatomy(c, q, W, h);
    if (a.a < 0.0) { i1 = i2; s1 = s2; i2 = i3; s2 = s3; continue; }
    if (VIEW == 0) o = vec4(clamp(a.rgb, 0.0, 1.0), clamp(a.a, 0.0, 1.0));
    else if (VIEW == 1) o.rgb = GLOW_COLOUR * c.glow * exp(-3.0 * dot(q, q)) * smoothstep(0.05, 0.5, W);
    else o = vec4(clamp(W, 0.0, 1.0), h, c.kind / 4.0, c.stage);
    return;
  }
}
"""


def _aspect(src):
    # the drawn frame's own shape decides what is in view, for both passes
    return "uniform vec2 frame;\n" + src.replace("ASPECT", "frame")


def look_glsl(world):
    return _aspect(_head(world) + _CELL + _LOOK + _ANATOMY[world] +
                   _MAIN.replace("GLOW_COLOUR", "vec3(%s)" % ", ".join(map(str, GLOW[world]))))


# ---------------------------------------------------------------------------------------------
# NumPy
# ---------------------------------------------------------------------------------------------

def _mix(a, b, t):
    t = np.asarray(t)
    if np.ndim(a) and np.shape(a)[-1] == 3 and (t.ndim == 0 or t.shape[-1] != 3 or t.ndim < np.ndim(b)):
        t = t[..., None]
    return a + (b - a) * t


def _ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _ring(x, at, w):
    return np.exp(-((x - at) / w) ** 2)


def _vnoise(x, y):
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    n = lambda a, b: h21(np.stack([ix + a, iy + b], -1).astype(np.float32))
    lo, hi = n(0, 0), n(0, 1)
    lo, hi = lo + (n(1, 0) - lo) * fx, hi + (n(1, 1) - hi) * fx
    return lo + (hi - lo) * fy


V = lambda *c: np.array(c, np.float32)


def _plant(c, x, y, W, h, time, stress):
    D, ph, st = np.hypot(x, y), c["stage"], min(max(stress, 0.0), 1.0)
    wall = V(.86, .88, .62)
    w2 = W - .11 - st * (.16 + .20 * h) * (.7 + .6 * _vnoise(x * 2.5 + h * 40, y * 2.5 + h * 40))
    body = _ss(0, .035, w2)
    col = _mix(np.broadcast_to(V(.36, .58, .20), x.shape + (3,)), V(.55, .72, .26), h)
    col = _mix(col, V(.66, .84, .58), .75 * _ss(.14, .30, w2))
    th = np.arctan2(y, x) / TAU + .5 + time * .018 * np.where(h > .5, 1, -1) * (1 - st)
    gx = ((th * 10) % 1 - .5) / 10 * TAU * np.maximum(D, .2)
    green = 1 - _ss(.070, .092, np.hypot(gx * .8, (w2 - .105) * 1.15))
    s, o = .36 * _ss(.25, .75, ph), .20 * (1 - _ss(0, .3, ph))
    ox, oy = x - o * np.cos(h * TAU), y - o * np.sin(h * TAU)
    dn = np.minimum(np.hypot(ox - s, oy), np.hypot(ox + s, oy))
    nuc = 1 - _ss(.150, .175, dn)
    hgt = .30 + .45 * _ss(0, .5, w2)
    # stomata
    ell, pore = np.hypot(x / .74, y / .56), np.hypot(x / .40, y / (.03 + .17 * (1 - st)))
    guard = 1 - _ss(.96, 1.0, ell)
    seam = (1 - _ss(.015, .035, np.abs(y))) * (np.abs(x) >= .38)
    gc = _mix(np.broadcast_to(V(.22, .46, .16), x.shape + (3,)), V(.10, .32, .08), _ss(.52, .62, _vnoise(x * 9 + h * 60, y * 9 + h * 60)))
    gc = _mix(gc, wall * .9, np.maximum(seam, _ring(pore, 1.12, .14)))
    gc = _mix(gc, V(.02, .05, .03), 1 - _ss(.9, 1.05, pore))
    pcol = _mix(_mix(col, V(.62, .80, .50), .5 * np.ones_like(x)), gc, guard)
    phgt = _mix(hgt * .8, .95 * np.sqrt(np.maximum(1 - ell * ell * .8, 0)) * _ss(.8, 1.4, pore), guard)
    # everything else
    col = _mix(_mix(col, V(.10, .36, .08), green), V(.90, .66, .50), nuc * .9)
    col = _mix(col, V(.55, .38, .30), 1 - _ss(.045, .065, dn))
    is_pore = c["kind"] == 1
    col = np.where(is_pore[..., None], pcol, col)
    hgt = np.where(is_pore, phgt, hgt + .12 * green + .18 * nuc)
    body = np.where(is_pore, np.maximum(body, guard), body)
    col = _mix(col, wall, _ss(.65, 1, ph) * (1 - _ss(.03, .06, np.abs(x))) * (ph >= .001))
    col, hgt = _mix(np.broadcast_to(V(.16, .20, .11), col.shape), col, body), _mix(.12, hgt, body)
    dead = np.where(c["kind"] == 2, 1 - c["health"], 0)
    col = _mix(col, V(.36, .23, .11) * (.6 + .7 * _vnoise(x * 5 + h * 90, y * 5 + h * 90))[..., None], dead * .92)
    hgt = _mix(hgt, .10, dead)
    edge = 1 - _ss(.075, .11, W)
    col = _mix(col, _mix(np.broadcast_to(wall, col.shape), V(.50, .38, .22), dead * .7), edge)
    return col, _mix(hgt, .72, edge)


def _swimmer(x, y, grown, act, h, time):
    back = np.maximum(-x - .02, 0)
    y = y + .20 * act * np.sin(7 * back - time * (7 + 3 * h) + h * TAU) * back * 1.6
    head = np.hypot((x - .16) / 1.25, y) - .235
    n = .08 + .74 * grown
    t = np.clip(back / n, 0, 1)
    tail = np.maximum(np.abs(y) - .135 * (1 - t) * (1 - .35 * np.sin(t * 3.14159)), np.maximum(x - .1, back - n))
    return np.minimum(head, tail)


def _spawn(c, x, y, W, h, time, stress):
    D, ph, kind = np.hypot(x, y), c["stage"], c["kind"]
    # swimmers
    d = _swimmer(x, y, 1.0, .85, h, time)
    in_ = 1 - _ss(-.012, .012, d)
    sc = _mix(np.broadcast_to(V(.30, .23, .15), x.shape + (3,)), V(.52, .42, .26), _ss(-.10, 0, d))
    sc = _mix(sc, V(.80, .68, .38), .55 * _ss(.55, .8, _vnoise(x * 16 + h * 30, y * 16 + h * 30)))
    eye = np.minimum(np.hypot(x - .26, y - .125), np.hypot(x - .26, y + .125))
    sc = _mix(_mix(sc, V(.85, .70, .30), 1 - _ss(.045, .055, eye)), V(.02, .02, .02), 1 - _ss(.026, .036, eye))
    sh = np.where(in_ > .01, (.35 + .6 * _ss(0, .22, -d)) * in_, -1.0)
    # jelly
    gone = np.where(kind == 3, c["health"], 1.0)
    jelly = V(.17, .23, .25) + V(.34, .42, .42) * _ring(W, .05, .035)[..., None] + V(.13, .17, .18) * _ring(D, .64, .03)[..., None]
    jelly = jelly + V(.10, .12, .12) * _ss(.72, .9, _vnoise(x * 3 + h * 50 + time * .05, y * 3 + h * 50 + time * .05))[..., None]
    jelly = jelly * (.35 + .65 * gone)[..., None]
    hgt = .45 * np.sqrt(np.clip(W * 1.6, 0, 1)) * (.4 + .6 * gone)
    # the embryo
    t = _ss(.55, .85, ph)
    rot = 3.14159 * t * (h - .5) + .25 * t * np.sin(time * (.7 + h) + h * 40)
    ex, ey = np.cos(rot) * x - np.sin(rot) * y, np.sin(rot) * x + np.cos(rot) * y
    ball = np.hypot(ex * (1 - .22 * _ss(.42, .6, ph)), ey) - .40
    d = _mix(ball, _swimmer(ex / .92, ey / .92, _ss(.6, 1, ph), .5 * _ss(.8, 1, ph), h, time) * .92, t)
    in_ = 1 - _ss(-.012, .012, d)
    col = _mix(np.broadcast_to(V(.20, .14, .10), x.shape + (3,)), V(.66, .58, .42), _ss(-.05, .30, -ey - .12 + .12 * t) * (1 - .7 * t))
    many = np.exp2(np.minimum(np.floor(ph / .065), 6))
    d1, d2 = np.full(x.shape, 9.0), np.full(x.shape, 9.0)
    busy = (ph < .5) & (many > 1)
    if busy.any():
        for n in range(int(many[busy].max())):
            a = np.where(many < 3, h * TAU + n * 3.14159, np.where(many < 5, h * TAU + n * 1.570796, n * 2.39996 + h * TAU))
            r = np.where(many < 5, .22, .40 * np.sqrt((n + .5) / many))
            e = np.where(n < many, np.hypot(ex - r * np.cos(a), ey - r * np.sin(a)), 9.0)
            d2 = np.where(e < d1, d1, np.minimum(d2, e))
            d1 = np.minimum(d1, e)
    cleft = np.where(busy, (1 - _ss(0, .055, d2 - d1)) * (1 - _ss(.38, .5, ph)), 0)
    groove = _ring(ph, .52, .06) * (1 - _ss(.02, .06, np.abs(ey))) * (np.abs(ex) <= .32)
    dent = np.maximum(cleft, groove)
    col = col * (1 - .65 * dent)[..., None]
    lump = .55 + .45 * _ss(0, .3, -d) - .30 * dent
    fuzz = _vnoise(np.arctan2(y, x) * 9 + h * 30, D * 7 - time * .05 + h * 30)
    bad = kind == 1
    in_ = np.where(bad, 1 - _ss(.36, .60, D - .26 * fuzz), in_)
    col = np.where(bad[..., None], _mix(np.broadcast_to(V(.62, .60, .54), col.shape), V(.88, .87, .82), fuzz), col)
    lump = np.where(bad, .4 + .4 * fuzz, lump)
    husk, swim = kind == 3, kind == 2
    out = np.where(husk[..., None], jelly, _mix(jelly, col, in_))
    hgt = np.where(husk, hgt, _mix(hgt, lump, in_))
    return np.where(swim[..., None], sc, out), np.where(swim, sh, hgt)


def _coral(c, x, y, W, h, time, stress):
    D, th, fam, kind, health = np.hypot(x, y), np.arctan2(y, x) / TAU + .5, c["stage"], c["kind"], c["health"]
    col = _mix(np.broadcast_to(V(.93, .34, .30), x.shape + (3,)), V(.97, .62, .36), _ss(0, .5, fam))
    col = _mix(col, V(.72, .36, .66), _ss(.55, .9, fam)) * (.82 + .3 * h)[..., None]
    col = np.where((kind == 1)[..., None], _mix(col, V(1, .93, .80), .65 * np.ones_like(x)), col)
    bright = (.5 + .5 * np.cos(TAU * 12 * th)) * _ss(.16, .42, D) * (1 - _ss(.66, .92, D))
    col = _mix(col, V(.95, .93, .87), np.clip(1 - health, 0, 1))
    col = _mix(col, np.minimum(col * 1.35 + .05, 1), bright)
    col = col * (1 - .55 * (1 - _ss(.08, .22, D)))[..., None]
    sway = .52 + .10 * np.sin(time * 1.4 + h * TAU + np.floor(th * 12) * 1.7)
    arm = (1 - _ss(.055, .095, np.hypot(((th * 12) % 1 - .5) / 12 * TAU * D, D - sway))) * health
    col = _mix(col, V(.78, 1, .80), arm * .8)
    hgt = .25 + .5 * np.sqrt(np.maximum(1 - .85 * D * D, 0)) + .14 * bright + .15 * arm - .25 * (1 - _ss(.06, .2, D))
    a = np.where(kind == 3, 1 - health, 0)
    turf = _vnoise(x * 6 + h * 50 + .25 * np.sin(time + h * 9), y * 6 + h * 50)
    col = _mix(col, _mix(np.broadcast_to(V(.10, .17, .06), col.shape), V(.40, .50, .16), turf), a)
    hgt = _mix(hgt, .3 + .5 * turf, a) * _ss(-.02, .14, W)
    return col * (.55 + .45 * _ss(0, .12, W))[..., None], hgt


_NP = {"plant": _plant, "spawn": _spawn, "coral": _coral}


def moment(keys, clock, swell):
    k = min(max(clock * KEYS, 0.0), len(keys) - 1.001)
    a = int(k)
    u, v, f = keys[a], keys[a + 1], np.float32(k - a)
    m = u + (v - u) * f
    fell = v[:, 6] < u[:, 6] - 0.3
    return {"x": m[:, 0], "y": m[:, 1], "r": m[:, 2] * np.float32(swell), "angle": m[:, 3], "kind": u[:, 4], "health": m[:, 5],
            "stage": np.where(fell, u[:, 6], m[:, 6]), "glow": m[:, 7]}


def draw(world, view, keys, clock, stress, time, w, h):
    """The picture as float32 (h, w, 4), row 0 at the bottom."""
    c = moment(keys, clock, SWELL[world])
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    px, py = (xs / w - 0.5) * (w / h), ys / h - 0.5
    best, ids = np.full((3, h, w), 1e5, np.float32), np.full((3, h, w), -1)
    for i in np.flatnonzero(c["r"] >= 1e-4):          # only the pixels a disc can own, or be the neighbour of an owner in
        r = c["r"][i]
        reach = r * 2.2
        x0, x1 = (int(np.clip(((v / (w / h)) + 0.5) * w, 0, w)) for v in (c["x"][i] - reach, c["x"][i] + reach + 1 / h))
        y0, y1 = (int(np.clip((v + 0.5) * h, 0, h)) for v in (c["y"][i] - reach, c["y"][i] + reach + 1 / h))
        if x1 <= x0 or y1 <= y0:
            continue
        box = (slice(y0, y1), slice(x0, x1))
        s = (px[box] - c["x"][i]) ** 2 + (py[box] - c["y"][i]) ** 2 - r * r
        if world == "spawn" and c["kind"][i] == 2:
            s = np.where(s < 0, s - 10, 1e6)
        b, d = best[(slice(None), *box)], ids[(slice(None), *box)]
        first, second, third = s < b[0], (s >= b[0]) & (s < b[1]), (s >= b[1]) & (s < b[2])
        b[2] = np.where(first | second, b[1], np.where(third, s, b[2]))
        d[2] = np.where(first | second, d[1], np.where(third, i, d[2]))
        b[1], d[1] = np.where(first, b[0], np.where(second, s, b[1])), np.where(first, d[0], np.where(second, i, d[1]))
        b[0], d[0] = np.where(first, s, b[0]), np.where(first, i, d[0])
    out = np.zeros((h, w, 4), np.float32)
    if view != "colour":
        out[..., 3] = 1
    todo = np.ones((h, w), bool)
    for layer in range(2 if world == "spawn" else 1):
        on = todo & (ids[layer] >= 0) & (best[layer] <= 0)
        if not on.any():
            break
        i, j, s1, s2 = ids[layer][on], ids[layer + 1][on], best[layer][on], best[layer + 1][on]
        m = {k: v[i] for k, v in c.items()}
        dx, dy = px[on] - m["x"], py[on] - m["y"]
        away = m["r"] - np.hypot(dx, dy)
        apart = np.hypot(c["x"][j] - m["x"], c["y"][j] - m["y"])
        away = np.where((j >= 0) & (s1 > -5), np.minimum(away, (s2 - s1) / (2 * np.maximum(apart, 1e-4))), away)
        dx, dy, W, hsh = dx / m["r"], dy / m["r"], away / m["r"], h11((i + 1).astype(np.float32))
        x, y = np.cos(m["angle"]) * dx + np.sin(m["angle"]) * dy, np.cos(m["angle"]) * dy - np.sin(m["angle"]) * dx
        col, hgt = _NP[world](m, x, y, W, hsh, time, stress)
        solid = hgt >= 0
        if view == "glow":
            pic = np.concatenate([V(*GLOW[world]) * (m["glow"] * np.exp(-3 * (x * x + y * y)) * _ss(.05, .5, W))[..., None], np.ones(x.shape + (1,))], -1)
        elif view == "data":
            pic = np.stack([np.clip(W, 0, 1), hsh, m["kind"] / 4, m["stage"]], -1)
        else:
            pic = np.concatenate([np.clip(col, 0, 1), np.clip(hgt, 0, 1)[..., None]], -1)
        spot = np.argwhere(on)[solid]
        out[spot[:, 0], spot[:, 1]] = pic[solid]
        todo[spot[:, 0], spot[:, 1]] = False
        todo &= ~((best[layer] > 0) | (ids[layer] < 0))
    return out
