"""A colony's rules, drawn as a plant that grows by being used.

    reef = Colony("coral")
    tree = Decisions(reef)
    src(tree).out(o1)                    # rgb = colour, alpha = height
    src(tree.glow).out(o0)               # light running up the branches cells are taking right now
    src(o1).layer(src(tree.labels))      # the questions, written beside their forks

The trunk is the first question. Every fork is an answer, yes to one side (warm light) and no to the other (cool), and every
bud is an action. A branch starts as a hair and thickens with each cell that comes this way (r^3 is proportional to use, as in a
Venation), so the finished plant shows what the colony mostly did, and the light shows what it is doing.
"""
from __future__ import annotations

import colorsys
import math

import numpy as np

from .colony import CURVES, KEYS, Colony
from .core import Texture
from .passes import PassTexture

STEPS = 9                       # capsules per branch
ACTION_COLOURS = {"rest": (.50, .55, .50), "grow": (.45, .85, .35), "divide": (1.0, .78, .30), "develop": (.55, .85, .60),
                  "hatch": (.55, .90, 1.0), "extend": (.95, .62, .40), "fork": (1.0, .45, .45), "bud": (1.0, .60, .80),
                  "recover": (.55, 1.0, .85), "die": (.60, .30, .20), "stoma": (.35, 1.0, .55), "dead": (.60, .30, .20),
                  "spoiled": (.92, .90, .84), "bleached": (.97, .95, .88), "algae": (.50, .68, .20), "polyp": (1.0, .50, .42)}


class _Labels(Texture):
    """The questions and actions: white letters with a dark edge, so they stay readable over a branch."""

    def __init__(self, tree, size=(1280, 720)):
        self.tree, self.size, self.name, self._array = tree, size, tree.name + "_labels", None

    def render(self) -> np.ndarray:
        from PIL import Image as PILImage, ImageDraw

        from .drawing import find_font
        W, H = self.size
        img = PILImage.new("L", (W, H), 0)
        edge = PILImage.new("L", (W, H), 0)
        d, halo = ImageDraw.Draw(img), ImageDraw.Draw(edge)
        used: list = []
        for node in self.tree.of.tree.nodes:
            act = "act" in node
            text = node["text"] if act else node["text"] + "?"
            font = find_font(None, max(int(H * (0.0185 if act else 0.021)), 8))
            box = d.textbbox((0, 0), text, font=font)
            w, h = box[2] - box[0], box[3] - box[1]
            x, y = (node["x"] / (W / H) + 0.5) * W, (0.5 - node["y"]) * H
            x, y = (x - w / 2, y - 0.032 * H - h) if act else (x + 0.018 * H, y - h / 2 + 0.012 * H)
            x = min(max(x, 4), W - w - 4)
            while any(x < b[2] + 6 and x + w + 6 > b[0] and y < b[3] + 2 and y + h + 2 > b[1] for b in used) and y > 2:
                y -= 0.5 * h                             # step aside for a label already there
            used.append((x, y, x + w, y + h))
            d.text((x - box[0], y - box[1]), text, fill=255, font=font)
            halo.text((x - box[0], y - box[1]), text, fill=205, font=font, stroke_width=max(H // 240, 1))
        a, b = np.asarray(img), np.asarray(edge)
        return np.stack([a, a, a, np.maximum(a, b)], -1)

    def array(self) -> np.ndarray:
        if self._array is None:
            self._array = (self.render()[::-1].astype(np.float32) / 255).copy()
        return self._array


class Decisions(PassTexture):
    _counter = 0

    def __init__(self, colony: Colony, box=(0.04, 0.03, 0.96, 0.90), aspect: float = 16 / 9, width: float = 0.022, seed: int = 0):
        """``box``: where the plant stands, (left, bottom, right, top) in 0..1. ``width``: radius of the trunk in screen heights."""
        if not isinstance(colony, Colony):
            raise TypeError("Decisions draws the rules of a Colony")
        self.of, self.width, self.clock = colony, float(width), colony.clock
        self._setup("colour")
        self._shape = self._flow = None
        self._layout(box, aspect, np.random.default_rng(seed))
        self.glow, self.labels = _Light(self), _Labels(self)

    def _setup(self, view):
        Decisions._counter += 1
        self.view, self.name = view, f"decisions{Decisions._counter}"
        self.inputs, self.params = {}, {"clock": self.clock}
        self._seen = self._picture = None

    def _layout(self, box, aspect, rng):
        nodes = self.of.tree.nodes
        x0, x1 = ((v - 0.5) * aspect for v in (box[0], box[2]))
        y0, y1 = (v - 0.5 for v in (box[1], box[3]))
        ends = [i for i, n in enumerate(nodes) if "act" in n]
        deep = max(n["depth"] for n in nodes) + 1
        # yes is on the left at every other fork, so long runs of "no" zigzag upwards instead of leaning over
        order: list = []

        def walk(i):
            n = nodes[i]
            if "act" in n:
                order.append(i)
            else:
                for side in (("yes", "no") if n["depth"] % 2 == 0 else ("no", "yes")):
                    walk(n[side])
        walk(0)
        for k, i in enumerate(order):
            nodes[i]["x"] = x0 + (x1 - x0) * (k + 0.5) / len(ends)
        for i in reversed(range(len(nodes))):
            n = nodes[i]
            n["y"] = y0 + (y1 - y0) * ((n["depth"] + 1) / deep) ** 0.9 + rng.uniform(-.012, .012)
            if "act" not in n:
                n["x"] = 0.5 * (nodes[n["yes"]]["x"] + nodes[n["no"]]["x"])
        self.ground = (nodes[0]["x"], y0)

    # -- geometry and use ------------------------------------------------------------------
    @property
    def shape(self) -> np.ndarray:
        """(capsules, 3, 4): ends x0 y0 x1 y1 | distance from the root at each end, node, bud? | action colour, warm"""
        if self._shape is None:
            nodes, out, far = self.of.tree.nodes, [], {}
            for i, n in enumerate(nodes):
                a = np.array(self.ground if n["parent"] is None else (nodes[n["parent"]]["x"], nodes[n["parent"]]["y"]))
                b, rise = np.array([n["x"], n["y"]]), n["y"] - (self.ground[1] if n["parent"] is None else nodes[n["parent"]]["y"])
                t = np.linspace(0, 1, STEPS + 1)[:, None]
                c1, c2 = a + [0.35 * (b[0] - a[0]), 0.30 * rise], b - [0, 0.55 * rise]
                p = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t * t * c2 + t ** 3 * b
                p[:, 0] += 0.010 * np.sin(t[:, 0] * 9 + i * 2.4) * np.sin(np.pi * t[:, 0])
                s = far.get(n["parent"], 0.0) + np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
                far[i] = s[-1]
                word = n["text"].split()[-1] if n["text"].startswith("become") else n["text"]
                hue = ACTION_COLOURS.get(word) or colorsys.hsv_to_rgb((sum(map(ord, word)) * 0.0737) % 1, .55, 1.0)
                warm = {"yes": 1.0, "no": 0.0, None: 0.5}[n["side"]]
                for k in range(STEPS):
                    out.append([[*p[k], *p[k + 1]], [s[k], s[k + 1], i, 0], [*hue, warm]])
                if "act" in n:
                    out.append([[*p[-1], *p[-1]], [s[-1], s[-1], i, 1], [*hue, warm]])
            self._shape = np.array(out, np.float32)
        return self._shape

    @property
    def flow(self) -> np.ndarray:
        """(moments, nodes, 4): how busy a branch is, 0..1; how thick it has grown; whether it was ever used."""
        if self._flow is None:
            used = self.of.life.used
            every = CURVES // KEYS
            total = np.cumsum(used, 0)[::every]
            level, rows = np.zeros(used.shape[1]), []
            for k in range(len(used)):
                level = level * math.exp(-1 / (CURVES * 0.5)) + used[k]
                if k % every == 0:
                    rows.append(level.copy())
            busy = np.array(rows)
            busy = (busy / max(np.percentile(busy[:, 0], 95), 1e-6)) ** 0.4
            thick = (total / max(total[-1, 0], 1)) ** (1 / 3)
            self._flow = np.stack([np.clip(busy, 0, 1.2), thick, np.minimum(total, 1), total * 0], -1).astype(np.float32)
        return self._flow

    # -- drawing -----------------------------------------------------------------------------
    def plan(self) -> dict:
        s, f = self.shape, self.flow
        ints = {"COUNT": len(s), "MOMENTS": len(f), "VIEW": int(self.view == "glow")}
        tex = {"shapeT": "#shape", "flowT": "#flow"}
        head = _COMMON.replace("WIDTH", f"{self.width:.6f}")
        return {"targets": {"ids": {"w": 480, "h": 270, "n": 1}, "view": {"frame": True, "n": 1}},
                "tables": {"shape": {"w": 3, "h": len(s), "data": s}, "flow": {"w": f.shape[1], "h": len(f), "data": f}},
                "programs": {"ids": head + _IDS, "look": head + _LOOK},
                "passes": [{"prog": "ids", "out": "ids", "ints": ints, "tex": tex},
                           {"prog": "look", "out": "view", "ints": ints, "tex": {**tex, "idsT": "ids:0"}}]}

    def advance_np(self, env, t):
        key = (env.ctx.frame, env.ctx.time, env.w, env.h)
        if self._seen != key:
            self._picture = self._draw(self.values(env.ctx)["clock"], env.ctx.time, env.w, env.h)
            self._seen = key
        return self._picture

    def _draw(self, clock, time, w, h):
        s, flow = self.shape, self.flow
        k = min(max(clock * KEYS, 0.0), len(flow) - 1.001)
        now = flow[int(k)] + (flow[int(k) + 1] - flow[int(k)]) * (k - int(k))
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        px, py = (xs / w - 0.5) * (w / h), ys / h - 0.5
        best, near = np.full((h, w), 1e3), np.zeros((h, w), int)
        along, across = np.zeros((h, w)), np.zeros((h, w))
        for i, (ends, info, *_rest) in enumerate(s):
            r = _radius(self.width, now[int(info[2]), 1], info[3])
            pad = r + 0.03
            x0, x1 = (int(np.clip((v / (w / h) + 0.5) * w, 0, w)) for v in (min(ends[0], ends[2]) - pad, max(ends[0], ends[2]) + pad + 1 / h))
            y0, y1 = (int(np.clip((v + 0.5) * h, 0, h)) for v in (min(ends[1], ends[3]) - pad, max(ends[1], ends[3]) + pad + 1 / h))
            if x1 <= x0 or y1 <= y0:
                continue
            box = (slice(y0, y1), slice(x0, x1))
            dx, dy = ends[2] - ends[0], ends[3] - ends[1]
            t = np.clip(((px[box] - ends[0]) * dx + (py[box] - ends[1]) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
            ox, oy = px[box] - ends[0] - t * dx, py[box] - ends[1] - t * dy
            d = np.hypot(ox, oy) - r
            on = d < best[box]
            best[box], near[box] = np.where(on, d, best[box]), np.where(on, i, near[box])
            along[box] = np.where(on, info[0] + (info[1] - info[0]) * t, along[box])
            across[box] = np.where(on, (ox * dy - oy * dx) / max(math.hypot(dx, dy), 1e-6), across[box])
        info, tint, node = s[near, 1], s[near, 2], now[s[near, 1, 2].astype(int)]
        bud, r = info[..., 3], _radius(self.width, node[..., 1], info[..., 3])
        far, px1 = best >= 1e3, 1.0 / h
        cover = np.where(far, 0, np.clip(0.5 - best / px1, 0, 1))
        busy = node[..., 0]
        warm = np.array([.45, .70, 1.0]) + (np.array([1.0, .62, .25]) - np.array([.45, .70, 1.0])) * tint[..., 3:4]
        x = along * 5 - time * 0.9
        x = x - np.floor(x)
        bead = np.exp(-5 * (1 - x)) * (1 - _ease((x - .93) / .07)) * 1.6
        if self.view == "glow":
            soft = np.clip(-best / np.maximum(r, 1e-5) * 1.6, 0, 1) * ~far
            rgb = warm * (bead * busy * (1 - bud) * soft)[..., None] + tint[..., :3] * (busy * bud * soft)[..., None]
            return np.concatenate([rgb, np.ones((h, w, 1))], -1).astype(np.float32)
        dome = np.sqrt(np.clip(1 - (np.maximum(best + r, 0) / np.maximum(r, 1e-5)) ** 2, 0, 1))
        grain = 0.5 + 0.5 * np.sin(along * 420 + 9 * np.sin(along * 37 + across * 300))
        bark = np.array([.34, .25, .17]) + (np.array([.60, .52, .34]) - np.array([.34, .25, .17])) * (0.35 * grain + 0.5 * dome)[..., None]
        bark = bark + (np.array([.45, .58, .28]) - bark) * (0.65 * np.exp(-r / 0.0045))[..., None]          # young wood is green
        col = np.where(bud[..., None] > 0, tint[..., :3] * (0.55 + 0.45 * dome)[..., None], bark)
        return np.concatenate([col * cover[..., None], (cover * (0.25 + 0.75 * dome))[..., None]], -1).astype(np.float32)


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _radius(width, thick, bud):
    return np.where(np.asarray(bud) > 0, 0.0075 + 0.55 * width * thick, 0.0016 + width * thick)


class _Light(Decisions):
    def __init__(self, tree):
        self.whole, self.of, self.width, self.clock = tree, tree.of, tree.width, tree.clock
        self._setup("glow")

    shape = property(lambda self: self.whole.shape)
    flow = property(lambda self: self.whole.flow)


_COMMON = """
uniform sampler2D shapeT, flowT;
uniform float clock;
uniform int COUNT, MOMENTS;
uniform vec2 resolution, frame;
vec4 use(float node) {
  float k = clamp(clock * %.1f, 0.0, float(MOMENTS) - 1.001);
  int a = int(k), n = int(node + 0.5);
  return mix(texelFetch(flowT, ivec2(n, a), 0), texelFetch(flowT, ivec2(n, a + 1), 0), k - float(a));
}
float radius(float thick, float bud) { return bud > 0.5 ? 0.0075 + 0.55 * WIDTH * thick : 0.0016 + WIDTH * thick; }
vec3 capsule(int i, vec2 p, out vec4 info, out float r) {      // distance to the bark, place along it (0..1), offset across it
  vec4 e = texelFetch(shapeT, ivec2(0, i), 0);
  info = texelFetch(shapeT, ivec2(1, i), 0);
  r = radius(use(info.z).y, info.w);
  vec2 v = e.zw - e.xy;
  float t = clamp(dot(p - e.xy, v) / max(dot(v, v), 1e-9), 0.0, 1.0);
  vec2 off = p - e.xy - t * v;
  return vec3(length(off) - r, t, (off.x * v.y - off.y * v.x) / max(length(v), 1e-6));
}
""" % KEYS

_IDS = """
out vec4 o;
void main() {
  vec2 p = (gl_FragCoord.xy / resolution - 0.5) * vec2(frame.x / frame.y, 1.0);
  vec3 best = vec3(1e3), id = vec3(-1.0);
  vec4 info; float r;
  for (int i = 0; i < COUNT; i++) {
    float s = capsule(i, p, info, r).x, n = float(i);
    if (s < best.x) { best = vec3(s, best.xy); id = vec3(n, id.xy); }
    else if (s < best.y) { best = vec3(best.x, s, best.y); id = vec3(id.x, n, id.y); }
    else if (s < best.z) { best.z = s; id.z = n; }
  }
  o = vec4(id, 1.0);
}
"""

_LOOK = """
uniform sampler2D idsT;
uniform float time;
uniform int VIEW;
out vec4 o;
void main() {
  vec2 grid = vec2(textureSize(idsT, 0)), uv = gl_FragCoord.xy / resolution;
  vec2 p = (uv - 0.5) * vec2(frame.x / frame.y, 1.0);
  ivec2 at = ivec2(floor(uv * grid - 0.5));
  vec3 best = vec3(1e3, 0.0, 0.0);
  vec4 info = vec4(0.0); float r = 1.0; int who = -1;
  for (int k = 0; k < 4; k++) {
    vec3 ids = texelFetch(idsT, clamp(at + ivec2(k & 1, k >> 1), ivec2(0), ivec2(grid) - 1), 0).rgb;
    for (int j = 0; j < 3; j++) {
      if (ids[j] < -0.5) continue;
      int i = int(ids[j] + 0.5);
      vec4 f; float q;
      vec3 d = capsule(i, p, f, q);
      if (d.x < best.x || (d.x == best.x && i < who)) { best = d; info = f; r = q; who = i; }
    }
  }
  o = vec4(0.0, 0.0, 0.0, float(VIEW));
  if (who < 0) return;
  vec4 tint = texelFetch(shapeT, ivec2(2, who), 0);
  float busy = use(info.z).x, along = mix(info.x, info.y, best.y), bud = info.w;
  if (VIEW == 1) {
    float x = fract(along * 5.0 - time * 0.9), soft = clamp(-best.x / max(r, 1e-5) * 1.6, 0.0, 1.0);
    float bead = exp(-5.0 * (1.0 - x)) * (1.0 - smoothstep(.93, 1.0, x)) * 1.6;
    vec3 warm = mix(vec3(.45, .70, 1.0), vec3(1.0, .62, .25), tint.a);
    o.rgb = warm * bead * busy * (1.0 - bud) * soft + tint.rgb * busy * bud * soft;
    return;
  }
  float cover = clamp(0.5 - best.x * frame.y, 0.0, 1.0), h = max(best.x + r, 0.0) / max(r, 1e-5);
  float dome = sqrt(clamp(1.0 - h * h, 0.0, 1.0)), grain = 0.5 + 0.5 * sin(along * 420.0 + 9.0 * sin(along * 37.0 + best.z * 300.0));
  vec3 bark = mix(vec3(.34, .25, .17), vec3(.60, .52, .34), 0.35 * grain + 0.5 * dome);
  bark = mix(bark, vec3(.45, .58, .28), 0.65 * exp(-r / 0.0045));                // young wood is green
  vec3 col = bud > 0.5 ? tint.rgb * (0.55 + 0.45 * dome) : bark;
  o = vec4(col * cover, cover * (0.25 + 0.75 * dome));
}
"""
