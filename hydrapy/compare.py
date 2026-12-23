"""Fixed-frame NumPy/GLSL comparison with portable pixel-diff evidence."""

import hashlib
import json
import math
from pathlib import Path


def compare_frames(cpu, gl, threshold=0, diff_scale=8):
    """Return metrics and an amplified absolute-diff image for two uint8 RGB frames."""
    import numpy as np

    cpu = np.asarray(cpu)
    gl = np.asarray(gl)
    if cpu.dtype != np.uint8 or gl.dtype != np.uint8:
        raise ValueError("comparison frames must have dtype uint8")
    if cpu.shape != gl.shape or cpu.ndim != 3 or cpu.shape[2] != 3:
        raise ValueError(f"comparison frames must be identically shaped HxWx3 RGB, got {cpu.shape} and {gl.shape}")
    if cpu.shape[0] == 0 or cpu.shape[1] == 0:
        raise ValueError("comparison frames must not be empty")
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")
    if not 1 <= diff_scale <= 255:
        raise ValueError("diff_scale must be between 1 and 255")

    delta = cpu.astype(np.int16) - gl.astype(np.int16)
    absolute = np.abs(delta)
    pixel_max = absolute.max(axis=2)
    differing = pixel_max != 0
    channels = ("red", "green", "blue")
    per_channel = {}
    for index, name in enumerate(channels):
        values = absolute[..., index]
        per_channel[name] = {
            "mean_absolute_error": float(values.mean()),
            "max_absolute_error": int(values.max()),
            "different_value_fraction": float(np.count_nonzero(values) / values.size),
        }
    metrics = {
        "mean_absolute_error": float(absolute.mean()),
        "root_mean_squared_error": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
        "max_absolute_error": int(absolute.max()),
        "different_pixel_count": int(np.count_nonzero(differing)),
        "different_pixel_fraction": float(differing.mean()),
        "pixels_above_threshold": int(np.count_nonzero(pixel_max > threshold)),
        "pixel_fraction_within_threshold": float(np.mean(pixel_max <= threshold)),
        "per_channel": per_channel,
    }
    difference = np.clip(absolute * diff_scale, 0, 255).astype(np.uint8)
    return metrics, difference


def _digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def render_fixed_frame(patch, backend, time, fps=30.0, size=None, warmup=0,
                       nearest=False, compute=False, fast_noise=False):
    """Render one frame after identical warm-up times on an isolated patch."""
    if not math.isfinite(time):
        raise ValueError("time must be finite")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    times = [time + (index - warmup) / fps for index in range(warmup + 1)]
    if backend == "cpu":
        from .backend_np import Renderer, to_uint8
        renderer = Renderer(patch, size=size, fps=fps, filter="nearest" if nearest else "linear")
        for timestamp in times:
            rgba = renderer.step(timestamp)
        return to_uint8(rgba, patch.composite_alpha)
    if backend == "gl":
        from .backend_gl import GLRenderer
        renderer = GLRenderer(patch, size=size, fps=fps, compute=compute, fast_noise=fast_noise)
        try:
            for timestamp in times:
                renderer.step(timestamp)
            return renderer.read()
        finally:
            renderer.release()
    raise ValueError(f"unknown backend: {backend}")


def compare_patches(cpu_patch, gl_patch, out, time=0.0, fps=30.0, size=None,
                    warmup=0, threshold=0, diff_scale=8, nearest=False,
                    compute=False, fast_noise=False):
    """Render separate patch instances and write CPU, GLSL, diff PNGs and report.json."""
    if cpu_patch is gl_patch:
        raise ValueError("CPU and GLSL comparisons need independent patch instances")
    if size is None and tuple(gl_patch.size) != tuple(cpu_patch.size):
        raise ValueError("CPU and GLSL patch sizes differ; pass an explicit size")
    size = tuple(size or cpu_patch.size)
    cpu = render_fixed_frame(cpu_patch, "cpu", time, fps, size, warmup, nearest)
    gl = render_fixed_frame(gl_patch, "gl", time, fps, size, warmup,
                            compute=compute, fast_noise=fast_noise)
    metrics, difference = compare_frames(cpu, gl, threshold, diff_scale)

    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=True)
    from .export import save_png
    save_png(cpu, str(destination / "cpu.png"))
    save_png(gl, str(destination / "glsl.png"))
    save_png(difference, str(destination / "diff.png"))
    report = {
        "format": "hydrapy-frame-comparison-v1",
        "time": time,
        "fps": fps,
        "warmup_frames": warmup,
        "warmup_times": [time + (index - warmup) / fps for index in range(warmup)],
        "size": {"width": cpu.shape[1], "height": cpu.shape[0]},
        "threshold": threshold,
        "diff_scale": diff_scale,
        "cpu_sampling": "nearest" if nearest else "linear",
        "gl_compute": compute,
        "metrics": metrics,
        "frames": {
            "cpu": {"file": "cpu.png", "rgb_sha256": _digest(cpu)},
            "glsl": {"file": "glsl.png", "rgb_sha256": _digest(gl)},
            "diff": {"file": "diff.png", "rgb_sha256": _digest(difference)},
        },
    }
    (destination / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
