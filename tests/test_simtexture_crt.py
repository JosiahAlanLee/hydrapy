"""Tests for generalized uzdoom-nullrun SimTexture export, CRT display pass, and photosafety gate."""
from __future__ import annotations

import json
import numpy as np
import pytest

from hydrapy.nca import NCAModel
from hydrapy.simtexture import (
    CRTConfig,
    RESERVED_UNIFORMS,
    SimTextureBundle,
    check_photosafe,
    export_ca_simtexture,
    export_chladni_simtexture,
    export_nca_simtexture,
    export_pixel_osc_simtexture,
    export_rd_simtexture,
    render_simtexture_frames,
    validate_parameters,
    write_tv_suite,
    zscript_tv_driver,
)


def test_parameter_and_bundle_validation():
    for reserved in sorted(RESERVED_UNIFORMS):
        with pytest.raises(ValueError, match="reserved"):
            validate_parameters({reserved: 1.0})

    with pytest.raises(ValueError, match="Invalid GLSL"):
        validate_parameters({"1bad": 0.0})

    with pytest.raises(ValueError, match="At most 64"):
        validate_parameters({f"p{i}": 0.0 for i in range(65)})

    with pytest.raises(ValueError, match="finite"):
        validate_parameters({"beat": float("nan")})

    with pytest.raises(ValueError, match="finite"):
        validate_parameters({"beat": 1e7})

    with pytest.raises(ValueError, match="resolution"):
        export_rd_simtexture(resolution=64)

    with pytest.raises(ValueError, match="resolution"):
        export_rd_simtexture(resolution=1024)

    with pytest.raises(ValueError, match="updaterate"):
        export_rd_simtexture(updaterate=60.0)

    with pytest.raises(ValueError, match="Unknown CRT palette"):
        CRTConfig(palette="ultraviolet")

    with pytest.raises(ValueError, match="Unknown CA mode"):
        export_ca_simtexture(mode="not-a-rule")


def test_gldefs_zscript_and_suite_export(tmp_path):
    bundles = [
        export_rd_simtexture("NRTV_RD"),
        export_ca_simtexture("NRTV_CA", mode="coral"),
        export_pixel_osc_simtexture("NRTV_OSC", geometry=2),
        export_chladni_simtexture("NRTV_CHLD"),
        export_nca_simtexture(NCAModel.random(channels=4, hidden=8, scale=0.01), "NRTV_NCA", crt=CRTConfig(palette="raw")),
    ]

    for b in bundles:
        gd = b.gldefs()
        assert f"simulationtexture {b.name}" in gd
        assert f'stepshader "shaders/{b.name.lower()}_step.frag"' in gd
        assert f'displayshader "shaders/{b.name.lower()}_display.frag"' in gd
        assert f"resolution {b.resolution}" in gd
        assert "texture2D(" not in b.step
        assert "texture2D(" not in b.display
        assert "#version 330 core" in b.step
        assert "#version 330 core" in b.display
        for pname in b.parameters:
            assert f"parameter {pname} " in gd

    written = write_tv_suite(bundles, tmp_path)
    assert written["gldefs"].is_file()
    assert written["zscript"].is_file()
    assert written["manifest"].is_file()

    manifest = json.loads(written["manifest"].read_text(encoding="utf-8"))
    assert [s["name"] for s in manifest["screens"]] == [b.name for b in bundles]

    zs = written["zscript"].read_text(encoding="utf-8")
    assert 'version "4.14"' in zs
    assert "NRHeavy.GetBeat()" in zs
    assert "NRHeavy.IsPlaying()" in zs
    assert 'SimTexture.SetParam("NRTV_CHLD", "beat", beat);' in zs
    assert 'SimTexture.Seed("NRTV_RD",' in zs
    assert "REGT_ADDROF" not in zs

    with pytest.raises(ValueError, match="at least one"):
        zscript_tv_driver([])


def test_photosafe_metric_pass_and_fail_cases():
    # Smooth slow luminance ramp passes easily.
    smooth = np.zeros((30, 64, 128, 3), dtype=np.uint8)
    for i in range(30):
        smooth[i] = int(30 + i * 2)
    ok = check_photosafe(smooth, fps=15.0)
    assert ok["passed"] is True
    assert ok["flash_pairs_1s"] == 0
    assert ok["max_regional_step"] < 0.05

    # Alternating black/white strobe in one 16x8 region triggers opposite-sign flash pairs.
    strobe = np.full((16, 64, 128, 3), 24, dtype=np.uint8)
    for i in range(16):
        if i % 2 == 1:
            strobe[i, :16, :16, :] = 235
    bad = check_photosafe(strobe, fps=15.0)
    assert bad["passed"] is False
    assert bad["max_regional_step"] >= 0.10
    assert bad["flash_pairs_1s"] > 0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: export_rd_simtexture("NRTV_RD", resolution=128, crt=CRTConfig(palette="amber")),
        lambda: export_ca_simtexture("NRTV_CA", mode="star-wars", resolution=128, crt=CRTConfig(palette="phosphor")),
        lambda: export_pixel_osc_simtexture("NRTV_OSC", geometry=1, resolution=128, crt=CRTConfig(palette="cyan")),
        lambda: export_chladni_simtexture(
            "NRTV_CHLD",
            resolution=128,
            crt=CRTConfig(palette="amber", ruttetra_amount=0.045),
        ),
    ],
)
def test_gpu_simtexture_crt_abi_and_photosafe(factory):
    moderngl = pytest.importorskip("moderngl")
    ctx = moderngl.create_standalone_context(backend="egl", require=330)
    bundle = factory()

    def param_fn(step: int, t: float):
        # Simulate 144 BPM score beat progression + combat tension swell.
        return {
            "beat": t * (144.0 / 60.0),
            "tension": 0.20 + 0.55 * (0.5 - 0.5 * np.cos(t * 1.2)),
        }

    def seed_fn(step: int, t: float):
        # Periodic bar hits + edge-wrapping brush + negative erase brush.
        if step == 8:
            return [(0.5, 0.5, 0.12, 0, 0.85)]
        if step == 20:
            return [(0.98, 0.25, 0.10, 0, 0.75)]
        if step == 32:
            return [(0.5, 0.5, 0.14, 0, -0.75)]
        return []

    try:
        frames = render_simtexture_frames(bundle, frames=48, param_fn=param_fn, seed_fn=seed_fn, ctx=ctx)
    finally:
        ctx.release()

    assert frames.shape == (48, 128, 128, 3)
    assert frames.dtype == np.uint8
    # Screen must be visually alive (neither black nor flat constant) and evolve over time.
    assert float(frames[-1].std()) > 5.0
    assert float(np.abs(frames[-1].astype(np.float32) - frames[0].astype(np.float32)).mean()) > 0.4

    report = check_photosafe(frames, fps=bundle.updaterate)
    assert report["passed"] is True, f"{bundle.name} failed photosafety: {report}"
    assert report["flash_pairs_1s"] == 0
    assert report["max_regional_step"] < 0.10


def test_gpu_nca_with_crt_display_and_seed_response():
    moderngl = pytest.importorskip("moderngl")
    ctx = moderngl.create_standalone_context(backend="egl", require=330)
    model = NCAModel.random(channels=4, hidden=12, scale=0.01)
    bundle = export_nca_simtexture(
        model,
        name="NRTV_NCA",
        rate=1.0,
        resolution=128,
        crt=CRTConfig(palette="monochrome", yiq_chroma=0.015),
    )

    def seed_fn(step: int, t: float):
        if step == 2:
            return [(0.5, 0.5, 0.22, 0, 0.45), (0.5, 0.5, 0.22, 1, 0.35)]
        return []

    try:
        frames = render_simtexture_frames(bundle, frames=24, seed_fn=seed_fn, ctx=ctx)
    finally:
        ctx.release()

    assert frames.shape == (24, 128, 128, 3)
    assert float(frames[4].std()) > 2.0
    # Seeding at step 2 must visibly change the screen relative to step 0.
    assert float(np.abs(frames[4].astype(np.float32) - frames[0].astype(np.float32)).mean()) > 1.0
