"""hydrapy — Hydra's video synth as a Python library, with a modular-synth twist.

    from hydrapy import *
    osc(10, 0.1, 0.8).rotate(Lfo(0.1, lo=0, hi=6.28)).kaleid(5).out(o0)
    save_gif(render_frames(seconds=4), "out.gif")

Sources:  osc noise voronoi shape gradient solid src prev  +  fbm rings grid white
Coords:   rotate scale pixelate repeat repeatX repeatY kaleid scroll scrollX scrollY
          +  polar unpolar twist fisheye mirror wobble glitch
Colour:   posterize shift invert contrast brightness luma thresh color saturate hue
          colorama sum r g b a  +  fold gamma levels dither palette grain vignette
Combine:  add sub layer blend mult diff mask  +  lighten darken screen overlay wipe transition
Modulate: modulate modulateRepeat modulateRepeatX modulateRepeatY modulateKaleid
          modulateScrollX modulateScrollY modulateScale modulatePixelate modulateRotate
          modulateHue  +  displace
Texture:  blur mipblur sharpen edge emboss dilate erode life ca rd chroma bleed bake plane3d sphere3d cylinder3d pixelsort(CPU)
Paint:    stain alpha drops crackle veins scratches dust pan  (hydrapy.recipes: handpainted mothlight film)
Textures: src(o0) prev() delay(o0, k) Image Video Camera Bank Quilt Text Lines
Signals:  Lfo Seq Clock Env SH Drift Mouse Time Fn Fft Audio
Live:     CvIn CvOut (ES-6/ES-3 or any DC-coupled interface)  OscIn OscOut  Midi  Link  Probe  Soundtrack (drawn sound)
Glitch:   Fx (fxhash's $fx.rand, entropy locking)  EntropyLock  tear  shred
Mint:     Mint (draws/params/features per mint in the page)  switch  to_fxhash
Video:    psort ruttetra contours sinefold bits shear  ·  yiq linejitter headswitch dropouts ringing
          filmstock gate grain(size) set_frame_rate  (hydrapy.recipes: vhs super8)
Organic:  grow pulse tissue agate cells iridesce
Light:    Radiance (lamps, shadows, scattering)  Venation (leaf veins, mycelium)
Life:     Colony (plant tissue, frogspawn, coral)  ask (its rules)  Decisions (the rules as a plant)
Strokes:  harmonograph wave arc dab charcoal smear  ·  halftone boil polarRepeat  (hydrapy.recipes: studie cutout)
"""
from __future__ import annotations

from . import ops as _ops  # noqa: F401  (populates the registry)
from . import ops_paint as _ops_paint  # noqa: F401  (paint-on-film ops)
from . import ops_3d as _ops_3d  # noqa: F401  (plane/sphere/cylinder)
from . import ops_glitch as _ops_glitch  # noqa: F401  (tear/shred)
from . import ops_video as _ops_video  # noqa: F401  (psort/ruttetra/contours/bits/yiq/linejitter/...)
from . import ops_stroke as _ops_stroke  # noqa: F401  (harmonograph/wave/arc/dab/charcoal/smear/halftone/boil/polarRepeat)
from . import ops_marble as _ops_marble  # noqa: F401  (inkdrop/tine/swirl/ripple/disc)
from . import ops_fields as _ops_fields  # noqa: F401  (orbitVoronoi, signed distance fields)
from . import ops_material as _ops_material  # noqa: F401  (normals, lighting, reflections)
from . import ops_organic as _ops_organic  # noqa: F401  (grow/tissue/agate/cells/iridesce)
from . import ops_phase as _ops_phase  # noqa: F401  (independent pixel oscillators)
from . import ops_automata as _ops_automata  # noqa: F401  (ca: Life-like rules per pixel, asynchronous)
from . import ops_inversion as _ops_inversion  # noqa: F401  (circle inversion)
from . import ops_newton as _ops_newton  # noqa: F401  (Newton basin fractals)
from . import ops_namagiri as _ops_namagiri  # noqa: F401  (Rogers-Ramanujan continued fraction)
from . import ops_quasicrystal as _ops_quasicrystal  # noqa: F401
from . import ops_schottky as _ops_schottky  # noqa: F401
from . import ops_theta as _ops_theta  # noqa: F401
from . import ops_mocktheta as _ops_mocktheta  # noqa: F401
from . import ops_kleinian as _ops_kleinian  # noqa: F401
from . import ops_coxeter as _ops_coxeter  # noqa: F401  (Euclidean reflection groups)
from . import ops_hyperbolic as _ops_hyperbolic  # noqa: F401  (hyperkaleid/mobius/hyperfade: the Poincaré disk and band)
from .ops_automata import CA_MODES, CA_RULES
from .core import (REGISTRY, Bank, Camera, Chain, Ctx, External, FrameSource, Image, Input, Op, Output, Patch, Texture, Transform, Video,
                   default_patch, normalize_args, reset_patch)
from .cellular import CARule, Cellular, MultiCA1D, WOLFRAM3, WOLFRAM5
from .geometry import flora_lines, fuzzy_paths, subdivide
from .wire import catmull_rom, lathe_wire, project_wire, sweep_wire
from .timeline import Timeline, Track
from .sdf3d import SDF3, raymarch
from .synth import Quilt, quilt
from .nca import NCA, NCAModel
from .physarum import Physarum
from .radiance import Radiance
from .venation import Venation
from .colony import Colony, ask
from .decisions import Decisions
from .analysis import Beats, Flow
from .vector import XY, Contours, Harmonograph, Lissajous, Paths, Rose, chain_contours, streamlines, to_plotter_svg
from .drawing import Lines, Text, meadow, plant, to_svg
from .live import (CvIn, CvOut, Link, LiveValue, Midi, MidiClock, OscIn, OscOut, Probe, Soundtrack, Transport, TrigPhase, audio_devices,
                   register_hook, VideoOut, close_resources)
from .mint import Mint, switch
from .signals import SH, Audio, Clock, Const, Decay, Drift, EntropyLock, Env, Expr, Fft, Fn, Fx, Lfo, Mouse, Seq, Signal, Time, as_signal

from .controls import Param
from .scenes import scene, scene_transition
from . import tracker

__version__ = "0.1.0"


# ---------------------------------------------------------------------------
# Build the chainable API from the registry
# ---------------------------------------------------------------------------

def _make_source(op: Op):
    def source(*args, **kwargs) -> Chain:
        return Chain([Transform(op, normalize_args(op, args, dict(kwargs)))])
    source.__name__ = op.name
    source.__doc__ = f"{op.doc}\n\nargs: " + ", ".join(f"{i.name}={i.default}" for i in op.inputs)
    return source


def _make_method(op: Op):
    def method(self: Chain, *args, **kwargs) -> Chain:
        return self._with(op, normalize_args(op, args, dict(kwargs)))
    method.__name__ = op.name
    method.__doc__ = f"{op.doc}\n\nargs: " + ", ".join(f"{i.name}={i.default}" for i in op.inputs)
    return method


_sources: dict[str, callable] = {}
for _name, _op in REGISTRY.items():
    if _op.kind == "src":
        _sources[_name] = _make_source(_op)
        globals()[_name] = _sources[_name]
    else:
        setattr(Chain, _name, _make_method(_op))

# snake_case aliases for the camelCase Hydra names
for _name, _op in list(REGISTRY.items()):
    import re as _re
    _snake = _re.sub(r"(?<!^)(?=[A-Z])", "_", _name).lower()
    if _snake != _name:
        if _op.kind == "src":
            globals()[_snake] = globals()[_name]
        else:
            setattr(Chain, _snake, getattr(Chain, _name))


# ---------------------------------------------------------------------------
# Default patch and Hydra-style globals
# ---------------------------------------------------------------------------

_patch = default_patch()
o0, o1, o2, o3 = _patch.outputs


def render(output: Output | None = None) -> Patch:
    """Choose which output is displayed (Hydra's ``render(o1)``)."""
    return default_patch().render(output)


def hush():
    default_patch().hush()


def set_bpm(bpm: float):
    default_patch().bpm = float(bpm)


def set_resolution(width: int, height: int):
    default_patch().size = (int(width), int(height))


def speed(s: float):
    default_patch().speed = float(s)


def set_frame_rate(fps: float | None):
    """Hold pixels and feedback at ``fps`` updates/second; audio and presentation keep running."""
    default_patch().frame_rate = float(fps) if fps else None


def set_hydra_screen(on: bool = True):
    """Store and show the outputs as Hydra does, for a patch that must match hydra.ojack.xyz.

    y runs down the screen instead of up, outputs hold 8 bits from 0 to 1 and are sampled without
    smoothing (hydrapy's own keep half floats past that range, bilinear). Imported ``.js`` sketches
    have it on; a Python patch keeps hydrapy's screen unless it asks."""
    default_patch().hydra_screen = bool(on)


def set_composite_alpha(on: bool = True):
    """Display (and probe) RGB x alpha over black instead of Hydra's plain RGB.

    For patches built in straight alpha (strokes, Text, pigment layers kept transparent with
    ``over``). Leave it off for Hydra-style chains: ``.r()/.g()/.b()``, ``mult``, ``luma`` and
    ``mask`` all use alpha as a number, not as coverage.
    """
    default_patch().composite_alpha = bool(on)


def set_fast_noise(on: bool = True):
    """GPU ``noise()`` (and every op built on it) from one texture lookup instead of 3D simplex noise
    computed per pixel: cheaper on phones and integrated GPUs. It is value noise scaled to simplex's
    range and feature size, so it looks alike but not identical. The desktop GL renderer and the HTML
    export honour it; the NumPy renderer and GPU compute kernels keep the exact noise."""
    default_patch().fast_noise = bool(on)


def patch() -> Patch:
    return default_patch()


# ---------------------------------------------------------------------------
# Rendering / export shortcuts
# ---------------------------------------------------------------------------

from .backend_np import Renderer, iter_frames, render_chain, render_frames  # noqa: E402
from .encoding import VideoEncoder, video_encoders  # noqa: E402
from .export import (chain_to_hydra, patch_to_hydra, save_gif, save_mp4, save_png, to_ansi, to_fxhash, to_html,  # noqa: E402
                     to_image)
from .glsl import compile_chain, compile_output, compile_patch  # noqa: E402
from .hydra_import import from_hydra  # noqa: E402


def add_op(op: Op):
    """Register a user-defined op and attach it to Chain (or expose it as a source)."""
    from .core import register
    register(op)
    if op.kind == "src":
        _sources[op.name] = _make_source(op)
        globals()[op.name] = _sources[op.name]
    else:
        setattr(Chain, op.name, _make_method(op))
    return op


def ops() -> list[str]:
    """Names of every available op."""
    return list(REGISTRY)


def describe(name: str) -> str:
    op = REGISTRY[name]
    args = ", ".join(f"{i.name}={i.default}" for i in op.inputs)
    extra = " (Hydra)" if op.hydra else " (new)"
    cpu = " [CPU only]" if op.cpu_only else ""
    return f"{op.kind:<12} {name}({args}){extra}{cpu}\n    {op.doc}"


__all__ = (
    list(_sources) + [
        "o0", "o1", "o2", "o3", "render", "hush", "set_bpm", "set_resolution", "set_frame_rate", "set_composite_alpha", "set_hydra_screen", "set_fast_noise", "speed", "patch",
        "Chain", "Patch", "Output", "Image", "Video", "Camera", "Bank", "Quilt", "quilt", "NCA", "NCAModel", "Physarum", "Radiance", "Venation", "Colony", "ask", "Decisions", "Beats", "Flow", "XY", "Contours", "Harmonograph", "Lissajous", "Paths", "Rose", "chain_contours", "streamlines", "to_plotter_svg", "Text", "Lines", "plant", "meadow", "to_svg",
        "FrameSource", "Cellular", "CARule", "CA_MODES", "CA_RULES", "MultiCA1D", "WOLFRAM3", "WOLFRAM5", "subdivide", "fuzzy_paths", "flora_lines",
        "catmull_rom", "lathe_wire", "project_wire", "sweep_wire", "Track", "Timeline",
        "SDF3", "raymarch",
        "Param", "scene", "scene_transition", "tracker", "VideoOut", "close_resources", "CvIn", "CvOut", "Link", "LiveValue", "Midi", "MidiClock", "OscIn", "OscOut", "Probe", "Soundtrack", "Transport", "TrigPhase", "audio_devices", "register_hook", "Ctx", "reset_patch", "default_patch",
        "Signal", "Lfo", "Seq", "Clock", "Env", "SH", "Decay", "Drift", "Mouse", "Time", "Fn", "Fx", "EntropyLock", "Mint", "switch", "Fft", "Audio", "Const", "Expr", "External", "as_signal",
        "Renderer", "iter_frames", "render_chain", "render_frames", "save_gif", "save_mp4", "save_png", "to_image", "to_ansi",
        "VideoEncoder", "video_encoders",
        "to_html", "to_fxhash", "chain_to_hydra", "patch_to_hydra", "from_hydra",
        "compile_chain", "compile_output", "compile_patch", "ops", "describe", "REGISTRY", "add_op", "Op", "Input",
    ]
)
