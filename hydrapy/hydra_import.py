"""Run Hydra JavaScript sketches as hydrapy patches.

The sketch is evaluated (``hydra_js``), so it may use the JavaScript that sketches really use: variables,
helper functions, loops, arrays with ``.fast()/.smooth()/.offset()/.ease()/.fit()``, arrow-function
parameters (``() => Math.sin(time)``, ``({time}) => ...``), ``o0..o3``, ``s0..s3`` with
``initCam/initImage/initVideo``, ``a.fft[n]``, ``setFunction({...})``, ``update``, ``bpm``, ``speed``,
``fps``, ``.out(oN)`` and ``render(oN)``.

    patch = from_hydra('''
        tiles = (n) => osc(n, 0.1, 1.2).kaleid(5)
        tiles(10).rotate(() => time * 0.1).add(tiles(30), [0, 0.5].smooth()).out()
    ''')
"""
from __future__ import annotations

import math
import re
import sys
from typing import Optional

from .core import (REGISTRY, Camera, Chain, Ctx, External, Image, Input, Op, Output, Patch, Texture, Transform, Video,
                   default_patch, normalize_args)
from .hydra_js import (ARRAY_STATICS, ARRAY_TYPE, UNDEF, Interpreter, JSArray, JSError, JSFunction, NotClosed, Parser, Scope,
                       assigned_in_functions, close, is_number, names_in, number, text, to_js, to_python)
from .signals import _EASINGS, Audio, Fft, Fn, Seq

HydraSyntaxError = JSError

_LIVE = ("time", "bpm", "width", "height")
_MOUSE = {"mouse.x": "mouse.x", "mouse.y": "mouse.y"}
_HYDRA_NAMES = {**{n: n for n in _LIVE}, **_MOUSE, "fft": "a.fft[{}]", "vol": "a.vol"}
_PAGE = "(window.inner{} || 1)"
_HTML_NAMES = {"time": "time", "bpm": "bpm", "width": _PAGE.format("Width"), "height": _PAGE.format("Height"),
               "mouse.x": f"(__mx * {_PAGE.format('Width')})", "mouse.y": f"((1 - __my) * {_PAGE.format('Height')})",
               "fft": "(__fft[{}] || 0)", "vol": "__vol"}
_PYTHON_NAMES = {**{n: f"_ctx.{n}" for n in _LIVE}, "mouse.x": "(_ctx.mouse[0] * _ctx.width)",
                 "mouse.y": "((1 - _ctx.mouse[1]) * _ctx.height)", "fft": "a.band_at(_ctx.time, {})",
                 "vol": "a.vol_at(_ctx.time)"}


class JSFn(Fn):
    """An arrow function used as a parameter: evaluated by the sketch's interpreter once per frame.

    As in Hydra, a call that fails or returns something that isn't a number gives the parameter's default.
    Exports write it as JavaScript or Python when it is a plain expression of the frame; one that keeps
    state is sampled over time like any other ``Fn``."""

    def __init__(self, fn: JSFunction, host: "HydraHost", default: float = 0.0):
        super().__init__(self.value)
        self.js_function, self.host, self.default = fn, host, default

    def value(self, ctx) -> float:
        host = self.host
        host.begin_frame(ctx)
        try:
            v = self.js_function(host.props)
        except JSError as e:
            host.warn(f"a parameter function failed, its default is used: {e}")
            return self.default
        if isinstance(v, bool) or not is_number(v) or not math.isfinite(v):
            return self.default
        return float(v)

    def bake(self, bpm: float = 30.0) -> list:
        """Sampling a function that counts must not move a running sketch on."""
        held, last = self.host.interp.globals.vars, self.host.last_time
        self.host.interp.globals.vars = dict(held)
        try:
            return super().bake(bpm)
        finally:
            self.host.interp.globals.vars, self.host.last_time = held, last

    def closed(self):
        """The function as one expression of the frame (see hydra_js.close), or None."""
        try:
            return close(self.js_function, self.host.props, self.host)
        except NotClosed:
            return None

    def _written(self, writer, names) -> Optional[str]:
        node = self.closed()
        if node is None or node[0] == "value":
            return None
        try:
            return writer(node, names)
        except NotClosed:
            return None

    @property
    def audio(self) -> Optional[Audio]:
        """The analyser the function listens to, if it does."""
        return self.host.audio if "a" in names_in(self.js_function.body) else None

    @property
    def stateful(self) -> bool:
        """True when evaluating it out of order would change the picture, or it can't be known ahead."""
        return bool(self.host.mutated or self.host.hooks or self.audio is not None or self.closed() is None)

    @property
    def js_source(self) -> Optional[str]:
        """Hydra JavaScript for the body, as the author wrote it when it needs nothing else from the sketch."""
        fn = self.js_function
        body = self._written(to_js, _HYDRA_NAMES)
        if body is None or fn.span is None or fn.body[0] != "return":
            return body
        plain = all(p[0] == "item" and p[1][0] == "object" and all(f[1] == ("name", f[0]) for f in p[1][1]) for p in fn.params)
        names = names_in(fn.body[1])
        if plain and all(fn.scope.find(n) is None for n in names):
            a, b = fn.body[2]
            return fn.interp.src[a:b]
        return body

    @property
    def python_source(self) -> Optional[str]:
        return self._written(to_python, _PYTHON_NAMES)

    def js(self) -> str:
        return self._written(to_js, _HTML_NAMES) or super().js()


class _Slot(Texture):
    """s0..s3: a sketch may use one before it is initialised, so what it holds is looked up at the end."""

    def __init__(self, name: str):
        self.name = name
        self.content: Texture = External(name, note=f"{name} was never initialised")


class _JSChain:
    """Hydra's chain objects change in place: ``x = osc(); x.rotate(1)`` rotates ``x``."""

    def __init__(self, chain: Chain):
        self.chain = chain


class _Make:
    """A function that builds or extends a chain: ``osc`` or ``pattern.rotate``."""

    def __init__(self, host, op, target: Optional[_JSChain] = None):
        self.host, self.op, self.target = host, op, target

    def __call__(self, *args):
        args = self.host.op_args(self.op, args)
        if self.target is None:
            return _JSChain(Chain([Transform(self.op, args)]))
        self.target.chain = self.target.chain._with(self.op, args)
        return self.target


class _Source:
    """``s0.initCam``, ``s0.init``...: keeps the text of its arguments for the note on a source hydrapy can't read."""

    def __init__(self, host, slot, method):
        self.host, self.slot, self.method, self.shown = host, slot, method, ""

    def __call__(self, *args):
        return self.host.source_init(self.slot, self.method, args, self.shown)


class _Marker:
    """An object the sketch can hold and the host answers for."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"[object {self.name}]"


_KINDS = ("src", "coord", "color", "combine", "combineCoord")


def _op_from_js(spec) -> Op:
    """``setFunction({name, type, inputs, glsl})`` as an Op: GLSL only."""
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not isinstance(spec.get("glsl"), str):
        raise JSError("setFunction() needs an object with name, type, inputs and glsl")
    name, kind = spec["name"], spec.get("type")
    if kind not in _KINDS:
        raise JSError(f"setFunction({name!r}): unknown type {text(kind)!r}")
    inputs = [Input("_c1" if kind == "combine" else "_c0", "chain", None)] if kind.startswith("combine") else []
    given = spec.get("inputs", UNDEF)
    for item in given if isinstance(given, JSArray) else []:
        label, type_ = text(item.get("name")), item.get("type", "float")
        if type_ not in ("float", "int", "sampler2D"):
            raise JSError(f"setFunction({name!r}): inputs of type {text(type_)} are not supported ({label})")
        default = item.get("default", UNDEF)
        inputs.append(Input(label, type_, float(default) if is_number(default) else None if type_ == "sampler2D" else 0.0))
    return Op(name, kind, inputs, glsl=spec["glsl"], hydra=True, identity=(), doc="Defined by the sketch with setFunction().")


class HydraHost:
    """What a sketch sees besides JavaScript: Hydra's functions, outputs, sources, clock and audio."""

    def __init__(self, patch: Patch):
        self.patch = patch
        self.ops: dict = {}                      # setFunction() definitions, this sketch's only
        self.slots = {f"s{i}": _Slot(f"s{i}") for i in range(4)}
        self.audio: Optional[Audio] = None
        self.hooks: dict = {}                    # update / afterUpdate
        self.ctx = Ctx(width=patch.size[0], height=patch.size[1], bpm=patch.bpm)
        self.last_time: Optional[float] = None
        self.mutated: set = set()
        self.notes: list = patch.import_notes
        self.warned: set = set()
        self.finished = False
        self.props, self.mouse, self.sound = _Marker("frame"), _Marker("mouse"), _Marker("audio")
        self.bands, self.window, self.synth = _Marker("fft"), _Marker("window"), _Marker("hydra")
        self.functions = {
            "render": self.render, "setFunction": self.set_function, "hush": self.hush,
            "setResolution": self.set_resolution, "loadScript": self.load_script, "screencap": lambda *_: UNDEF,
            "Date": lambda *_: number(self.ctx.time * 1000), "setInterval": self.timer, "setTimeout": self.timer,
        }
        self.interp: Optional[Interpreter] = None

    def note(self, message):
        if message not in self.notes:
            self.notes.append(message)

    def warn(self, message):
        if message not in self.warned:
            self.warned.add(message)
            print(f"hydrapy: {message}", file=sys.stderr)

    # -- running ---------------------------------------------------------
    def load(self, src: str, body):
        self.mutated |= assigned_in_functions(body)
        if self.interp is None:
            self.interp = Interpreter(src, self)
        self.interp.src = src

    def begin_frame(self, ctx):
        """Before the first function of a frame: the clock moves on and ``update`` runs."""
        self.ctx = ctx
        self.interp.steps = 0
        if ctx.time == self.last_time or not self.hooks:
            return
        dt = 1000.0 * (ctx.dt if self.last_time is None else max(0.0, ctx.time - self.last_time))
        self.last_time = ctx.time
        for name in ("update", "afterUpdate"):
            if name in self.hooks:
                try:
                    self.interp.call(self.hooks[name], dt)
                except JSError as e:
                    self.warn(f"{name}() failed: {e}")

    def finish(self):
        """Put the sources in place of s0..s3."""
        self.finished = True

        def settle(chain):
            for tr in chain.transforms:
                for i, a in enumerate(tr.args):
                    if isinstance(a, _Slot):
                        tr.args[i] = a.content
                    elif isinstance(a, Chain):
                        settle(a)
        for o in self.patch.active_outputs():
            settle(o.chain)

    # -- names -----------------------------------------------------------
    def lookup(self, name):
        if name in self.ops:
            return _Make(self, self.ops[name]) if self.ops[name].kind == "src" else UNDEF
        op = REGISTRY.get(name)
        if op is not None and op.kind == "src":
            return _Make(self, op)
        if name in self.functions:
            return self.functions[name]
        if name in _LIVE:
            return number(getattr(self.ctx, name))
        if re.fullmatch(r"o[0-3]", name):
            return self.patch.outputs[int(name[1])]
        if name in self.slots:
            return self.slots[name]
        named = {"mouse": self.mouse, "a": self.sound, "window": self.window, "globalThis": self.window,
                 "performance": self.window, "_hydra": self.synth}
        if name in named:
            return named[name]
        if name == "speed":
            return number(self.patch.speed)
        if name == "fps":
            return UNDEF if self.patch.frame_rate is None else number(self.patch.frame_rate)
        if name in ("innerWidth", "innerHeight"):
            return number(self.patch.size[name == "innerHeight"])
        return UNDEF

    def assign(self, name, value) -> bool:
        if name in ("bpm", "speed", "fps"):
            if is_number(value) and math.isfinite(value) and (value > 0 or name != "fps"):
                setattr(self.patch, "frame_rate" if name == "fps" else name, float(value))
                if name == "bpm":
                    self.ctx.bpm = float(value)
            return True
        if name in ("update", "afterUpdate"):
            if callable(value):
                self.hooks[name] = value
            return True
        return name == "time"

    def live_name(self, name):
        return ("live", name) if name in _LIVE else None

    def live_member(self, obj, key):
        if obj is self.props:
            return ("live", key) if key in _LIVE else ("value", self.mouse) if key == "mouse" else None
        if obj is self.mouse and key in ("x", "y"):
            return ("live", f"mouse.{key}")
        if obj is self.sound and key in ("fft", "vol"):
            self.get_audio()
            return ("live", "vol") if key == "vol" else ("value", self.bands)
        if obj is self.bands and is_number(key) and key >= 0:
            return ("live", "fft", int(key))
        return None

    # -- objects ---------------------------------------------------------
    def get(self, obj, key):
        if isinstance(obj, _JSChain):
            if key == "out":
                return lambda output=UNDEF, *_: self.out(obj, output)
            op = self.ops.get(key) or REGISTRY.get(key)
            return UNDEF if op is None or op.kind == "src" else _Make(self, op, obj)
        if isinstance(obj, JSArray):
            return self.array_method(obj, key)
        if isinstance(obj, _Slot):
            if key == "clear":
                return lambda *_: self.source_init(obj, "clear", [], "")
            return _Source(self, obj, key)
        if obj is self.props:
            return self.mouse if key == "mouse" else self.lookup(key) if key in _LIVE else UNDEF
        if obj is self.mouse:
            x, y = self.ctx.mouse[0] * self.ctx.width, (1 - self.ctx.mouse[1]) * self.ctx.height
            return {"x": number(x), "y": number(y), "buttons": 0.0}.get(key, UNDEF)
        if obj is self.sound:
            return self.audio_member(key)
        if obj is self.bands:
            i = number(key)
            return number(self.audio.band_at(self.ctx.time, int(i))) if 0 <= i < self.audio.bins else UNDEF
        if obj is self.window:
            if key == "now":
                return lambda *_: number(self.ctx.time * 1000)
            owner = self.interp.globals.vars
            return owner[key] if key in owner else self.lookup(key)
        if obj is ARRAY_TYPE:
            return ARRAY_STATICS.get(key, UNDEF)
        if obj == self.functions["Date"] and key == "now":
            return obj
        return UNDEF

    def set(self, obj, key, value) -> bool:
        if obj is self.window:
            if not self.assign(key, value):
                self.interp.globals.vars[key] = value
            return True
        return isinstance(obj, _Marker)          # a.settings = ..., mouse.x = ...: nothing to change here

    def array_method(self, arr, name):
        def ease(value="linear", *_):
            if callable(value):
                raise JSError("custom easing functions are not supported")
            if value in _EASINGS:                # Hydra: naming a curve switches smoothing on
                arr.easing, arr.smoothing = value, 1.0
            return arr

        def fit(lo=0.0, hi=1.0, *_):
            values = [number(v) for v in arr]
            low, span = min(values), (max(values) - min(values)) or 1.0
            return arr.like([lo + (v - low) / span * (hi - lo) for v in values])

        def setter(field, default, clean=number):
            def f(value=default, *_):
                setattr(arr, field, clean(value))
                return arr
            return f
        return {"fast": setter("speed", 1.0), "smooth": setter("smoothing", 1.0), "ease": ease, "fit": fit,
                "offset": setter("shift", 0.5, lambda v: math.fmod(number(v), 1.0))}.get(name, UNDEF)

    def get_audio(self) -> Audio:
        if self.audio is None:
            self.audio = Audio()  # microphone in the HTML export, silence offline
        return self.audio

    def audio_member(self, key):
        audio = self.get_audio()
        if key == "fft":
            return self.bands
        if key == "vol":
            return number(audio.vol_at(self.ctx.time))
        setter = {"setBins": audio.set_bins, "setSmooth": audio.set_smooth, "setScale": audio.set_scale,
                  "setCutoff": audio.set_cutoff}.get(key)
        if setter:
            return lambda v=UNDEF, *_: (setter(int(v) if key == "setBins" else v), UNDEF)[1] if is_number(v) else UNDEF
        return lambda *_: UNDEF                  # show(), hide(), onBeat()...

    # -- calls -----------------------------------------------------------
    def call_args(self, fn, nodes, scope, span):
        """Arguments of Hydra's own functions: ``osc(time / 4)`` has no arrow, so Hydra would read the
        clock once, when the line is run. Here it stays live, like ``osc(() => time / 4)``."""
        if isinstance(fn, _Source):
            shown = self.interp.src[span[0]:span[1]]
            fn.shown = shown[shown.find("(") + 1:-1]
        if isinstance(fn, _Make):
            if any(n[0] == "spread" for n in nodes):
                return None
            out = []
            for i, node in enumerate(nodes):
                value = self.interp.eval(node, scope)
                out.append(self.live_argument(node, scope) or value if is_number(value) else value)
            return out
        return None

    def live_argument(self, node, scope):
        names = names_in(node)
        if not any(n in _LIVE or n in ("mouse", "a") for n in names if scope.find(n) is None):
            return None
        held = {n: owner.vars[n] for n in names for owner in [scope.find(n)] if owner is not None}
        return JSFunction(("lambda", [], ("return", node, None), "", None), Scope(self.interp.globals, held), self.interp)

    def op_args(self, op: Op, values) -> list:
        out = []
        for inp, v in zip(op.inputs, values):            # Hydra ignores arguments past the last
            if v is UNDEF or v is None:
                if inp.default is None:
                    raise JSError(f"{op.name}() needs a value for {inp.name}")
                v = inp.default
            elif isinstance(v, _JSChain):
                v = v.chain
            elif isinstance(v, JSFunction):
                v = self.parameter(v, inp)
            elif isinstance(v, JSArray):
                v = self.sequence(v, op)
            elif isinstance(v, _Make):
                raise JSError(f"{op.name}() was given {v.op.name} without parentheses: did you mean {v.op.name}()?")
            elif is_number(v) and not math.isfinite(v):
                raise JSError(f"{op.name}({inp.name}) is not a finite number")
            elif not isinstance(v, (bool, float, int, Texture)):
                raise JSError(f"{op.name}({inp.name}) cannot take {text(v)[:40]!r}")
            out.append(v)
        for inp in op.inputs[len(out):]:
            if inp.default is None:
                raise JSError(f"{op.name}() needs a value for {inp.name}")
        try:
            return normalize_args(op, tuple(out), {})
        except (TypeError, ValueError) as e:
            raise JSError(str(e)) from None

    def parameter(self, fn: JSFunction, inp):
        signal = JSFn(fn, self, float(inp.default) if isinstance(inp.default, (int, float)) else 0.0)
        node = signal.closed()
        if node is not None and node[0] == "live" and node[1] == "fft":
            return Fft(self.get_audio(), node[2])
        return signal

    def sequence(self, arr: JSArray, op):
        values = [float(v) for v in arr if is_number(v) and math.isfinite(v)]
        if not values:
            raise JSError(f"{op.name}() was given an array without numbers")
        return Seq(values, arr.speed or 1.0, arr.smoothing, arr.shift, arr.easing)

    def out(self, chain: _JSChain, output):
        if output is UNDEF or output is None:
            output = self.patch.o0
        if not isinstance(output, Output):
            raise JSError("out() takes an output, o0 to o3")
        self.patch.assign(output, chain.chain)
        if self.finished:
            self.finish()
        return chain

    def render(self, output=UNDEF, *_):
        self.patch.render(output if isinstance(output, Output) else self.patch.o0)
        if output is UNDEF:
            self.note("render() shows all four outputs in Hydra; o0 is shown here")
        return UNDEF

    def set_function(self, spec=UNDEF, *_):
        op = _op_from_js(spec)
        self.ops[op.name] = op
        return UNDEF

    def hush(self, *_):
        self.patch.hush()
        self.hooks.clear()
        return UNDEF

    def set_resolution(self, w=UNDEF, h=UNDEF, *_):
        if is_number(w) and is_number(h) and 1 <= w <= 16384 and 1 <= h <= 16384:
            self.patch.size = (int(w), int(h))
            self.ctx.width, self.ctx.height = self.patch.size
        return UNDEF

    def load_script(self, url="", *_):
        self.note(f"loadScript({text(url)!r}) was not loaded: extensions don't run here")
        return UNDEF

    def timer(self, *_):
        self.note("setTimeout/setInterval are ignored: use update or an arrow function of time")
        return 0.0

    def source_init(self, slot: _Slot, method: str, args, shown: str):
        first = args[0] if args else UNDEF
        if method == "initCam":
            slot.content = Camera(int(first) if is_number(first) else 0)
        elif method in ("initImage", "initVideo") and isinstance(first, str):
            slot.content = (Image if method == "initImage" else Video)(first)
        elif method in ("initScreen", "init", "initStream"):
            # a p5 canvas, the screen, a stream: nothing to read offline. A black placeholder you can swap
            # for an Image/Video/Bank, or, for the p5 "hydra canvas on a plane" loop, src(oN).plane3d(...)
            slot.content = External(slot.name, note=f"{slot.name}.{method}({shown})")
        return UNDEF


_START = re.compile(r"^[ \t]*(?:render\s*\(|bpm\s*=|speed\s*=|s[0-3]\.|a\.(?:set|fft)|(?:%s)\s*\()|\.out\s*\(" % "|".join(
    sorted((n for n, o in REGISTRY.items() if o.kind == "src"), key=len, reverse=True)), re.M)
_SOURCE = re.compile(r"^\s*(s[0-3])\.(\w+)\((.*)\)\s*;?\s*$", re.S)


def hydra_statements(src: str) -> list[str]:
    """Split a JS file into the statements that look like Hydra: a Hydra source call (or render/bpm/
    speed/s0./a.) at the start of a line, continued by lines that start with a dot."""
    out, cur = [], None
    for line in src.splitlines():
        stripped = line.split("//")[0].rstrip()
        if not stripped.strip():
            continue
        if _START.match(stripped):
            if cur:
                out.append(cur)
            cur = stripped
        elif cur is not None and stripped.lstrip().startswith("."):
            cur += "\n" + stripped
        else:
            if cur:
                out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return out


def _run_lenient(src: str, host: HydraHost):
    """Run what can be run, one statement at a time, and note the Hydra lines that couldn't be."""
    parsed = Parser(src).program_lenient()
    host.load(src, [node for node, _, _ in parsed])

    def attempt(node, error, source):
        if error is None:
            try:
                host.interp.run([node])
                return
            except JSError as e:
                error = e
            except Exception as e:          # a stray `return`, a `break` outside a loop...
                error = JSError(type(e).__name__.strip("_").lower() + " in an unexpected place")
        m = _SOURCE.match(source)           # s0.init({src: canvas}): the canvas doesn't exist here
        if m:
            host.source_init(host.slots[m.group(1)], m.group(2), [], m.group(3))
        elif _START.search(source):
            host.note(f"skipped: {source.strip().splitlines()[0][:60]}...  ({error})")

    for item in parsed:
        attempt(*item)
    setup = host.interp.globals.vars.get("setup")       # p5 calls it; the sources are usually opened there
    if isinstance(setup, JSFunction) and setup.body[0] == "block":
        body = src[setup.span[0]:setup.span[1]]
        for stmt in hydra_statements(body[body.find("{") + 1:body.rfind("}")]):
            for item in Parser(stmt).program_lenient():
                attempt(*item)
    if not host.patch.active_outputs():                  # chains inside something that never ran here
        for stmt in hydra_statements(src):
            for item in Parser(stmt).program_lenient():
                attempt(*item)


def from_hydra(src: str, patch: Optional[Patch] = None, lenient: Optional[bool] = None) -> "Patch":
    """Run a Hydra sketch into a Patch (the default patch unless one is given).

    ``lenient`` (default: on when the text contains things that aren't Hydra, like a p5 sketch
    around the Hydra block) runs the statements that can be run and skips the rest; what was
    skipped or failed is in ``patch.import_notes``. ``lenient=False`` raises HydraSyntaxError instead.
    """
    patch = patch or default_patch()
    patch.composite_alpha = False  # Hydra displays RGB; its alpha can be an independent signal.
    patch.hydra_screen = True
    patch.import_notes = []
    if lenient is None:
        try:
            from_hydra(src, Patch(size=patch.size), lenient=False)
            lenient = False
        except JSError:
            lenient = True
    host = HydraHost(patch)
    if lenient:
        _run_lenient(src, host)
    else:
        body = Parser(src).program()
        host.load(src, body)
        try:
            host.interp.run(body)
        except JSError:
            raise
        except RecursionError:
            raise JSError("too much recursion") from None
        except Exception as e:
            raise JSError(f"{type(e).__name__}: {e}") from None
    host.finish()
    return patch


def chain_from_hydra(src: str) -> Chain:
    """Parse a single chain expression (``.out()`` optional) and return it."""
    patch = Patch()
    patch.import_notes = []
    host = HydraHost(patch)
    parser = Parser(src)
    node = parser.expression()
    host.load(src, [node])
    value = host.interp.eval(node, host.interp.globals)
    if not isinstance(value, _JSChain):
        raise JSError("this is not a chain")
    host.out(value, UNDEF)
    host.finish()
    return value.chain
