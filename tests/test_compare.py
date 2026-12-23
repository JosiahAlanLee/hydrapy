import json

import numpy as np
import pytest

from hydrapy.compare import compare_frames, compare_patches, render_fixed_frame


def test_identical_frames_have_zero_metrics_and_black_diff():
    frame = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    metrics, difference = compare_frames(frame, frame.copy())
    assert metrics["mean_absolute_error"] == 0
    assert metrics["different_pixel_count"] == 0
    assert metrics["pixel_fraction_within_threshold"] == 1
    assert not difference.any()


def test_metrics_threshold_channels_and_amplified_diff():
    cpu = np.zeros((1, 2, 3), dtype=np.uint8)
    gl = np.array([[[3, 0, 0], [0, 2, 1]]], dtype=np.uint8)
    metrics, difference = compare_frames(cpu, gl, threshold=2, diff_scale=10)
    assert metrics["mean_absolute_error"] == 1
    assert metrics["root_mean_squared_error"] == pytest.approx(np.sqrt(14 / 6))
    assert metrics["max_absolute_error"] == 3
    assert metrics["different_pixel_count"] == 2
    assert metrics["different_pixel_fraction"] == 1
    assert metrics["pixels_above_threshold"] == 1
    assert metrics["pixel_fraction_within_threshold"] == 0.5
    assert metrics["per_channel"]["red"]["max_absolute_error"] == 3
    assert metrics["per_channel"]["green"]["mean_absolute_error"] == 1
    assert difference.tolist() == [[[30, 0, 0], [0, 20, 10]]]


def test_invalid_frames_and_thresholds_are_rejected():
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="identically shaped"):
        compare_frames(frame, np.zeros((2, 2, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="dtype"):
        compare_frames(frame.astype(np.float32), frame)
    with pytest.raises(ValueError, match="threshold"):
        compare_frames(frame, frame, threshold=256)
    with pytest.raises(ValueError, match="diff_scale"):
        compare_frames(frame, frame, diff_scale=0)


def test_fixed_frame_uses_matching_warmup_times(monkeypatch):
    from hydrapy import backend_np
    calls = []

    class FakeRenderer:
        def __init__(self, patch, size, fps, filter):
            assert filter == "nearest"

        def step(self, timestamp):
            calls.append(timestamp)
            return np.zeros((2, 3, 4), dtype=np.float32)

    class Patch:
        composite_alpha = False

    monkeypatch.setattr(backend_np, "Renderer", FakeRenderer)
    frame = render_fixed_frame(Patch(), "cpu", time=2, fps=4, size=(3, 2), warmup=2, nearest=True)
    assert calls == [1.5, 1.75, 2.0]
    assert frame.shape == (2, 3, 3)
    with pytest.raises(ValueError, match="warmup"):
        render_fixed_frame(Patch(), "cpu", time=0, warmup=-1)


def test_compare_patches_writes_bound_report_and_images(monkeypatch, tmp_path):
    cpu = np.zeros((2, 3, 3), dtype=np.uint8)
    gl = np.full((2, 3, 3), 2, dtype=np.uint8)
    monkeypatch.setattr("hydrapy.compare.render_fixed_frame",
                        lambda patch, backend, *args, **kwargs: cpu if backend == "cpu" else gl)
    saved = []
    monkeypatch.setattr("hydrapy.export.save_png", lambda frame, path: saved.append((frame.copy(), path)))

    class Patch:
        size = (3, 2)

    report = compare_patches(Patch(), Patch(), tmp_path, time=1.25, warmup=3, threshold=1)
    assert [path.rsplit("/", 1)[-1] for _, path in saved] == ["cpu.png", "glsl.png", "diff.png"]
    assert report["warmup_times"] == [1.25 - 3 / 30, 1.25 - 2 / 30, 1.25 - 1 / 30]
    assert report["metrics"]["different_pixel_count"] == 6
    assert report["metrics"]["pixels_above_threshold"] == 6
    assert len(report["frames"]["cpu"]["rgb_sha256"]) == 64
    assert json.loads((tmp_path / "report.json").read_text()) == report


def test_compare_patches_requires_independent_patch_instances(tmp_path):
    class Patch:
        size = (3, 2)

    patch = Patch()
    with pytest.raises(ValueError, match="independent"):
        compare_patches(patch, patch, tmp_path)


def test_compare_cli_loads_independent_patches_and_forwards_options(monkeypatch, tmp_path, capsys):
    from hydrapy import cli
    patches = [object(), object()]
    monkeypatch.setattr(cli, "load_patch", lambda *args, **kwargs: patches.pop(0))
    captured = {}

    def fake_compare(cpu, gl, out, **kwargs):
        captured.update(cpu=cpu, gl=gl, out=out, **kwargs)
        return {"metrics": {"different_pixel_count": 0}}

    monkeypatch.setattr("hydrapy.compare.compare_patches", fake_compare)
    cli.main(["compare", "patch.py", "--time", "2.5", "--fps", "24", "--warmup", "3",
              "--size", "320x180", "--threshold", "2", "--diff-scale", "4",
              "--nearest", "--out", str(tmp_path)])
    assert captured["cpu"] is not captured["gl"]
    assert captured["time"] == 2.5
    assert captured["fps"] == 24
    assert captured["warmup"] == 3
    assert captured["size"] == (320, 180)
    assert captured["threshold"] == 2
    assert captured["diff_scale"] == 4
    assert captured["nearest"] is True
    assert "wrote" in capsys.readouterr().out
