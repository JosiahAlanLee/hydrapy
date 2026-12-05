"""Neural cellular automata: a texture that grows itself, and heals.

After Mordvintsev, Niklasson, Randazzo and Levin, *Self-Organising Textures* (Distill, 2021).
Every cell of a small grid carries ``channels`` numbers (the first three are its colour); each
step it looks at its 3x3 neighbourhood through four fixed filters (identity, Sobel x, Sobel y,
Laplacian), passes those through a two-layer network (a few thousand weights) and adds the result
to itself — at a random half of the cells each step.  Trained on one photograph
(``hydrapy nca train bark.jpg``, needs PyTorch: see ``hydrapy.nca_train``) the rule grows that
texture from nothing, keeps it alive, and repairs it when it is damaged.

    lichen = NCA("lichen.npz", size=(160, 90), speed=30)
    src(lichen).out(o0)

    shape(4, 0.2).scroll(Lfo(0.1, lo=-0.4, hi=0.4), 0).out(o1)
    moss = NCA("moss.npz", damage=o1)            # wherever o1 is bright the cells are wiped; they regrow
    src(moss).out(o0)

Controls (numbers or signals, so CV works): ``rate`` the fraction of cells updating each step
(0.5 trained; lower is slower and looser), ``perturb`` noise injected into the hidden channels
(the texture mutates, then settles), ``paint`` an output whose colour is written into the cells
(``paint_amount``), ``speed`` steps per second.  Runs on the NumPy and GL backends and in the HTML
export (WebGL2 float targets).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .core import Output, Texture
from .noise import h31
from .signals import as_signal

# filters in image coordinates: weight on x[row + dy, col + dx], rows going *down* the picture
_IDENT = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], np.float32)
_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
_SOBEL_Y = _SOBEL_X.T.copy()
_LAP = np.array([[1, 2, 1], [2, -12, 2], [1, 2, 1]], np.float32)
FILTERS = np.stack([_IDENT, _SOBEL_X, _SOBEL_Y, _LAP])          # (4, 3, 3), as in the Distill PyTorch notebook
CLAMP = 3.0                  # the state is clamped to ±CLAMP after each update, in training and at run time


class NCAModel:
    """Weights of a texture NCA: features (per channel: ident, sobel x, sobel y, laplacian) ->
    ``hidden`` ReLU units -> ``channels`` increments.  Feature index = channel * 4 + filter."""

    def __init__(self, w1, b1, w2, meta: Optional[dict] = None):
        self.w1 = np.asarray(w1, np.float32)                     # (hidden, 4 * channels)
        self.b1 = np.asarray(b1, np.float32)                     # (hidden,)
        self.w2 = np.asarray(w2, np.float32)                     # (channels, hidden)
        self.hidden, nf = self.w1.shape
        self.channels = self.w2.shape[0]
        if nf != 4 * self.channels or self.w2.shape[1] != self.hidden or self.b1.shape != (self.hidden,):
            raise ValueError("inconsistent NCA weights")
        if self.channels % 4:
            raise ValueError("NCA channels must be a multiple of 4 (they are packed into RGBA textures)")
        self.meta = dict(meta or {})

    @classmethod
    def load(cls, path: str) -> "NCAModel":
        d = np.load(path, allow_pickle=False)
        meta = {k[5:]: d[k].item() if d[k].shape == () else d[k].tolist() for k in d.files if k.startswith("meta_")}
        return cls(d["w1"], d["b1"], d["w2"], meta)

    def save(self, path: str) -> str:
        extra = {f"meta_{k}": np.asarray(v) for k, v in self.meta.items()}
        np.savez_compressed(path, w1=self.w1, b1=self.b1, w2=self.w2, **extra)
        return path

    @classmethod
    def random(cls, channels: int = 12, hidden: int = 96, seed: int = 0, scale: float = 0.1) -> "NCAModel":
        """An untrained rule (for tests and happy accidents: random rules make their own textures)."""
        rng = np.random.default_rng(seed)
        w1 = rng.normal(0, 1.0 / math.sqrt(4 * channels), (hidden, 4 * channels))
        b1 = rng.normal(0, 0.05, hidden)
        w2 = rng.normal(0, scale / math.sqrt(hidden), (channels, hidden))
        return cls(w1, b1, w2, {"source": "random", "seed": seed})

    @property
    def textures(self) -> int:
        return self.channels // 4


# -----------------------------------------------------------------------------
# NumPy step (state arrays are GL-oriented: row 0 = bottom, like every other hydrapy buffer)
# -----------------------------------------------------------------------------

def perceive(state: np.ndarray) -> np.ndarray:
    """(h, w, C) -> (h, w, 4C) with feature index c * 4 + f, circular boundaries."""
    h, w, c = state.shape
    feats = np.empty((h, w, c, 4), np.float32)
    feats[..., 0] = state
    left, right = np.roll(state, 1, 1), np.roll(state, -1, 1)
    up, down = np.roll(state, 1, 0), np.roll(state, -1, 0)
    dx, dy = right - left, up - down
    feats[..., 1] = np.roll(dx, 1, 0) + 2 * dx + np.roll(dx, -1, 0)
    feats[..., 2] = np.roll(dy, 1, 1) + 2 * dy + np.roll(dy, -1, 1)
    feats[..., 3] = (np.roll(left, 1, 0) + np.roll(right, 1, 0)
                     + np.roll(left, -1, 0) + np.roll(right, -1, 0)
                     + 2 * (left + right + up + down) - 12 * state)
    return feats.reshape(h, w, 4 * c)


def step_np(model: NCAModel, state: np.ndarray, step_index: int, rate: float = 0.5, perturb: float = 0.0,
            seed: float = 0.0, damage: Optional[np.ndarray] = None, paint: Optional[np.ndarray] = None,
            paint_amount: float = 0.5) -> np.ndarray:
    h, w, c = state.shape
    iy, ix = np.mgrid[0:h, 0:w].astype(np.float32)
    s = np.float32(step_index) + np.float32(seed) * np.float32(131.0)
    fire = h31(np.stack([ix, iy, np.full_like(ix, s)], axis=-1)) < rate
    new = np.clip(state, -CLAMP, CLAMP)
    if np.any(fire):
        f = perceive(state)[fire]
        hid = np.maximum(f @ model.w1.T + model.b1, 0.0)
        new[fire] = np.clip(state[fire] + hid @ model.w2.T, -CLAMP, CLAMP)
    if perturb:
        for ch in range(3, c):
            n = h31(np.stack([ix, iy, np.full_like(ix, s * np.float32(3.1) + np.float32(ch + 0.37))], axis=-1))
            new[..., ch] += np.float32(perturb) * (n - np.float32(0.5))
    if paint is not None:
        cov = np.clip(paint[..., :3].max(-1), 0.0, 1.0) * np.float32(paint_amount)
        new[..., :3] = new[..., :3] * (1 - cov[..., None]) + (paint[..., :3] - 0.5) * cov[..., None]
    if damage is not None:
        d = damage[..., 0] * 0.2125 + damage[..., 1] * 0.7154 + damage[..., 2] * 0.0721
        t = np.clip((d - 0.4) / 0.2, 0.0, 1.0)
        new = new * (1.0 - t * t * (3.0 - 2.0 * t))[..., None]
    return new.astype(np.float32)


def visible(state: np.ndarray) -> np.ndarray:
    rgb = np.clip(state[..., :3] + 0.5, 0.0, 1.0)
    return np.concatenate([rgb, np.ones(state.shape[:2] + (1,), np.float32)], axis=-1).astype(np.float32)


# -----------------------------------------------------------------------------
# GLSL (ES 1.00; the weights are compiled into the shader as constants)
# -----------------------------------------------------------------------------

def _f(v: float) -> str:
    s = f"{float(v):.7g}"
    if "e" not in s and "." not in s:
        s += ".0"
    return s


def _v4(vals) -> str:
    return "vec4(" + ", ".join(_f(v) for v in vals) + ")"


def step_glsl(model: NCAModel, k: int) -> str:
    """Portable single-target shader, also used by the browser renderer."""
    return _step_glsl(model, (k,), mrt=False)


def step_mrt_glsl(model: NCAModel) -> str:
    """Desktop multi-target update: perception and hidden activations are shared."""
    return _step_glsl(model, tuple(range(model.textures)), mrt=True)


def _step_glsl(model, outputs, mrt):
    T = model.textures
    lines = [
        "uniform vec2 res;",
        "uniform float stepIndex, rate, perturb, seed, paintAmount, damageOn, paintOn;",
        "uniform sampler2D damage, paint;",
    ] + [f"uniform sampler2D s{t};" for t in range(T)]
    if mrt:
        lines += [f"layout(location={k}) out vec4 nca_out{k};" for k in outputs]
    lines += [
        "void main() {",
        "  vec2 px = 1.0 / res;",
        "  vec2 uv = gl_FragCoord.xy * px;",
        "  vec2 cell = floor(gl_FragCoord.xy);",
        "  float s = stepIndex + seed * 131.0;",
        "  bool fire = _h31(vec3(cell, s)) < rate;",
    ]
    lines += [f"  vec4 o{k} = vec4(0.0);" for k in outputs]
    lines.append("  if (fire) {")
    # taps: image offset (dy, dx) is GL offset (dx, -dy)
    for t in range(T):
        lines.append(f"  vec4 F{t}_0 = vec4(0.0), F{t}_1 = vec4(0.0), F{t}_2 = vec4(0.0), F{t}_3 = vec4(0.0);")
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ks = FILTERS[:, dy + 1, dx + 1]
                if not np.any(ks):
                    continue
                v = f"texture2D(s{t}, fract(uv + vec2({_f(dx)}, {_f(-dy)}) * px))"
                lines.append(f"  {{ vec4 n = {v};")
                for fi in range(4):
                    if ks[fi]:
                        lines.append(f"    F{t}_{fi} += {_f(ks[fi])} * n;")
                lines.append("  }")
    for j in range(model.hidden):
        weights = {k: [model.w2[4 * k + i, j] for i in range(4)] for k in outputs}
        if not any(any(w) for w in weights.values()):
            continue
        terms = []
        for t in range(T):
            for fi in range(4):
                wv = [model.w1[j, (4 * t + i) * 4 + fi] for i in range(4)]
                if any(wv):
                    terms.append(f"dot(F{t}_{fi}, {_v4(wv)})")
        lines.append(f"  float h{j} = max(0.0, {_f(model.b1[j])} + {' + '.join(terms) or '0.0'});")
        for k, w in weights.items():
            if any(w):
                lines.append(f"  o{k} += h{j} * {_v4(w)};")
    lines.append("  }")
    for k in outputs:
        lines += [
            "  {",
            f"  vec4 x = clamp(texture2D(s{k}, uv) + o{k}, {_f(-CLAMP)}, {_f(CLAMP)});",
            "  if (perturb != 0.0) {",
            "    vec4 n = vec4(" + ", ".join(f"_h31(vec3(cell, s * 3.1 + {_f(4 * k + i + 0.37)}))" for i in range(4)) + ") - 0.5;",
            "    x += perturb * n" + (" * vec4(0.0, 0.0, 0.0, 1.0)" if k == 0 else "") + ";",
            "  }",
        ]
        if k == 0:
            lines += [
                "  if (paintOn > 0.5) {",
                "    vec4 p = texture2D(paint, uv);",
                "    float cov = clamp(max(p.r, max(p.g, p.b)), 0.0, 1.0) * paintAmount;",
                "    x.rgb = x.rgb * (1.0 - cov) + (p.rgb - 0.5) * cov;",
                "  }",
            ]
        lines += [
            "  if (damageOn > 0.5) {",
            "    float d = _luminance(texture2D(damage, uv).rgb);",
            "    x *= 1.0 - smoothstep(0.4, 0.6, d);",
            "  }",
            f"  {'nca_out' + str(k) if mrt else 'gl_FragColor'} = x;",
            "  }",
        ]
    lines.append("}")
    return "\n".join(lines) + "\n"


VIEW_GLSL = """uniform vec2 res;
uniform sampler2D s0;
void main() {
  vec4 x = texture2D(s0, gl_FragCoord.xy / res);
  gl_FragColor = vec4(clamp(x.rgb + 0.5, 0.0, 1.0), 1.0);
}
"""


def export_simtexture_glsl(model: NCAModel, *, rate: float = 0.5,
                           seed: float = 0.0) -> dict[str, str]:
    """Compile a four-channel rule for uzdoom-nullrun's OpenGL SimTexture ABI.

    Returns ``step`` and ``display`` GLSL 330 sources; the caller writes these
    into a PK3 and names them in a simulationtexture definition. One simulation
    update is one NCA step (``time / dt`` supplies the zero-based step index).
    Initialization clears state without advancing the rule. Seeds apply after
    the update: negative amount erases all four channels in the disc, positive
    amount adds to seedChannels[i]. No perturbation or paint input is exported.

    State and RGB projection match step_np/visible; no delta or luminance clamp
    is added. Safety depends on the trained rule and must be checked on capture.
    Floating-point stochastic hashes can differ between CPU and GPU; use rate=1
    for numerical parity checks independent of the update mask.
    """
    if model.channels != 4:
        raise ValueError("SimTexture requires exactly four NCA channels")
    if (not np.isfinite(rate) or not 0 <= rate <= 1 or not np.isfinite(seed)
            or abs(seed) > float(np.finfo(np.float32).max) / 131.0):
        raise ValueError("rate must be in [0, 1] and seed * 131 must fit a finite GLSL float")
    if not all(np.isfinite(x).all() for x in (model.w1, model.b1, model.w2)):
        raise ValueError("NCA weights must be finite")
    # Reuse the network emitter so perception order and sparse weight handling
    # cannot diverge from HydraPy's regular shader.
    body = step_glsl(model, 0).split("void main() {", 1)[1]
    body = body.split("  {\n  vec4 x = clamp", 1)[0]
    body = body.replace("1.0 / res", "1.0 / vec2(textureSize(previousState, 0))")
    body = body.replace("texture2D(s0,", "texture(previousState,")
    header = """#version 330 core
in vec2 uv;
out vec4 fragColor;
uniform sampler2D previousState;
uniform float time, dt;
uniform bool initializing;
uniform int seedCount;
uniform vec4 seeds[32];
uniform int seedChannels[32];
float _h31(vec3 p3) { p3 = fract(p3 * .1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
"""
    constants = (f"const float rate = {_f(rate)}, seed = {_f(seed)};\n"
                 "void main() {\n"
                 "  if (initializing) { fragColor = vec4(0.0); return; }\n"
                 "  float stepIndex = floor(time / dt + 0.5);\n")
    tail = """  vec4 x = clamp(texture(previousState, uv) + o0, -3.0, 3.0);
  for (int i = 0; i < min(seedCount, 32); ++i) {
    vec2 d = abs(uv - fract(seeds[i].xy));
    d = min(d, 1.0 - d);
    if (length(d) < seeds[i].z) {
      if (seeds[i].w < 0.0) x = vec4(0.0);
      else x[clamp(seedChannels[i], 0, 3)] += seeds[i].w;
    }
  }
  fragColor = x;
}
"""
    display = """#version 330 core
in vec2 uv;
out vec4 fragColor;
uniform sampler2D state;
void main() {
  fragColor = vec4(clamp(texture(state, uv).rgb + 0.5, 0.0, 1.0), 1.0);
}
"""
    return {"step": header + constants + body + tail, "display": display}


def shader_header(precision: str = "highp") -> str:
    from .noise import GLSL_NOISE
    return f"precision {'highp' if precision == 'mixed' else precision} float;\n" + GLSL_NOISE + "\n"


# -----------------------------------------------------------------------------
# The texture
# -----------------------------------------------------------------------------

class NCA(Texture):
    """A neural-CA texture for ``src()``.  ``model``: an ``NCAModel`` or a path to a ``.npz``."""

    _counter = 0

    def __init__(self, model, size=(160, 90), speed: float = 30.0, rate=0.5, perturb=0.0,
                 damage: Optional[Output] = None, paint: Optional[Output] = None, paint_amount=0.5,
                 seed: float = 0.0, max_steps: int = 8, filter: str = "linear"):
        self.model = model if isinstance(model, NCAModel) else NCAModel.load(model)
        self.size = (int(size[0]), int(size[1]))
        self.speed, self.max_steps, self.seed = float(speed), int(max_steps), float(seed)
        self.rate, self.perturb, self.paint_amount = as_signal(rate), as_signal(perturb), as_signal(paint_amount)
        self.damage, self.paint, self.filter = damage, paint, filter
        NCA._counter += 1
        self.name = f"nca{NCA._counter}"
        self.reset()

    def reset(self):
        self.state = np.zeros((self.size[1], self.size[0], self.model.channels), np.float32)
        self.step_index = 0
        self._target = None          # steps are a function of time: floor(t * speed)
        self._visible = None
        self.gpu_reset = True        # tells a GL renderer to clear its copy of the state

    def steps_due(self, t: float) -> int:
        """How many steps to run to reach time ``t`` (bounded by ``max_steps``); restarts if time goes back."""
        target = math.floor(t * self.speed + 1e-9)
        if self._target is None or target < self._target:
            if self._target is not None:
                self.reset()
            self._target = target
            return 1 if self.step_index == 0 else 0
        n = min(target - self._target, self.max_steps)
        self._target = target
        return n

    # NumPy backend
    def advance_np(self, env, t: float) -> np.ndarray:
        n = self.steps_due(t)
        if n:
            ctx = env.ctx
            w, h = self.size
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            st = np.stack([(xs + 0.5) / w, (ys + 0.5) / h], axis=-1)          # cell centres, as the shader samples
            dmg = env.sample(env.texture(self.damage), st) if self.damage is not None else None
            pnt = env.sample(env.texture(self.paint), st) if self.paint is not None else None
            for _ in range(n):
                self.state = step_np(self.model, self.state, self.step_index, float(self.rate(ctx)), float(self.perturb(ctx)),
                                     self.seed, dmg, pnt, float(self.paint_amount(ctx)))
                self.step_index += 1
            self._visible = None
        if getattr(self, "_visible", None) is None:
            self._visible = visible(self.state)
        return self._visible
