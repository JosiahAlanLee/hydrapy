"""Radiance (reciprocal holographic radiance cascades), its GPU and HTML plans, and the organic materials."""
import json
import math

import numpy as np
import pytest

from hydrapy import (Lfo, Patch, Radiance, Renderer, Venation, agate, cells, fbm, shape, solid, src)
from hydrapy.export import build_spec
from hydrapy.ops_organic import LOW, WAVE_RGB, grating
from hydrapy.radiance import cone_table, solve


def _gl():
    try:
        from hydrapy.backend_gl import _create_context
        _create_context().release()
        return True
    except Exception:
        return False


GL = _gl()


def _empty(h, w):
    return np.zeros((h, w, 3), np.float32)


def _white(dx, dy):
    return np.ones(np.shape(dx) + (3,))


def _march(eta, sigma, angles=180, step=0.1):
    """Brute force: walk rays from the middle of each cell through piecewise constant cells."""
    h, w = eta.shape
    ys, xs = np.mgrid[0:h, 0:w] + 0.5
    rng, out = np.random.default_rng(0), np.zeros((h, w))
    for k in range(angles):
        t = 2 * math.pi * (k + 0.5) / angles
        jx, jy = rng.random((2, h, w)) - 0.5
        clear, light = np.ones((h, w)), np.zeros((h, w))
        for i in range(int(math.hypot(w, h) / step)):
            x, y = xs + jx + math.cos(t) * (i + 0.5) * step, ys + jy + math.sin(t) * (i + 0.5) * step
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            at = np.clip(y.astype(int), 0, h - 1), np.clip(x.astype(int), 0, w - 1)
            s, e = np.where(ok, sigma[at], 0), np.where(ok, eta[at], 0)
            light += clear * e * np.where(s > 1e-6, -np.expm1(-s * step) / np.maximum(s, 1e-6), step)
            clear *= np.exp(-s * step)
        out += light * 2 * math.pi / angles
    return out


@pytest.mark.parametrize("size", [(16, 16), (9, 30), (33, 20)])
def test_uniform_sky_is_exactly_uniform_in_any_rectangle(size):
    sides = solve(_empty(*size), _empty(*size), _white)
    assert np.allclose(sides, math.pi / 2, rtol=2e-5)               # a quarter turn of radiance 1 from each side
    matter = np.full(size + (3,), 0.4, np.float32)                  # glowing at the sky's own radiance: nothing changes
    assert np.allclose(solve(matter, matter, _white).sum(0), 2 * math.pi, rtol=2e-5)


def test_light_is_reciprocal():
    rng = np.random.default_rng(1)
    sigma = (rng.random((20, 31, 1)) ** 4 * np.ones(3)).astype(np.float32)
    a, b = _empty(20, 31), _empty(20, 31)
    a[3, 5], b[16, 27] = 1, 1
    there, back = solve(a, sigma).sum(0)[16, 27, 0], solve(b, sigma).sum(0)[3, 5, 0]
    assert there > 0 and there == pytest.approx(back, rel=1e-4)


def test_solver_matches_brute_force_around_a_wall():
    eta, sigma = _empty(20, 28), _empty(20, 28)
    eta[4:7, 4:7], sigma[4:7, 4:7] = 1.5, 1.5
    sigma[6:18, 13:15] = 4
    sigma += 0.01
    got, want = solve(eta, sigma).sum(0)[..., 0], _march(eta[..., 0], sigma[..., 0])
    clear = sigma[..., 0] < 0.5
    assert np.abs(got - want)[clear].sum() / want[clear].sum() < 0.06
    assert got[12, 20] < 0.35 * got[3, 20]                          # behind the wall, against beside it


def test_light_arrives_from_the_side_it_is_on():
    eta = _empty(15, 31)
    eta[7, 2] = 1
    right, left, up, down = solve(eta, _empty(15, 31))[:, 7, 25, 0]
    assert left > 0.01 and max(right, up, down) < 0.05 * left


def test_cones_carry_the_same_measure_at_every_level():
    for n in (4, 64, 512):
        totals = [2 * lev.sum() - lev[0] for lev in cone_table(n)]
        assert np.allclose(totals, totals[-1], rtol=1e-4)


def _scene(p, **kw):
    (shape(24, .06, .02).scroll(-.2, .1).color(1, .5, .2) + shape(24, .05, .02).scroll(.3, -.1).color(.2, .5, 1)).out(p.o0, patch=p)
    shape(24, .3, .1).color(1, .4, .5).out(p.o1, patch=p)
    fbm(3, 3).out(p.o2, patch=p)
    args = dict(light=p.o0, solid=p.o1, relief=p.o2, size=(48, 27), bounces=2, sky=(.05, .06, .1), sun=(.3, .2, .1), sun_angle=2.4)
    args.update(kw)
    src(Radiance(**args)).out(p.o3, patch=p)
    p.render(p.o3)
    return p


SETTINGS = [{}, dict(stain=1, density=20), dict(view="field"), dict(size=(20, 50), bounces=1, relief=None),
            dict(ground="o2", solid=None, exposure=Lfo(.3, lo=.5, hi=2))]


def _patched(kw):
    p = Patch(size=(96, 54))
    return _scene(p, **{k: getattr(p, v) if v == "o2" else v for k, v in kw.items()})


@pytest.mark.skipif(not GL, reason="no GL context")
@pytest.mark.parametrize("kw", SETTINGS)
def test_gpu_matches_numpy(kw):
    from hydrapy.backend_gl import GLRenderer
    g, n = GLRenderer(_patched(kw)), Renderer(_patched(kw))
    try:
        for t in (0.5, 1.0):
            g.step(t)
            want = n.step(t)
        got = g.read_rgba()
    finally:
        g.release()
    assert want[..., :3].mean() > 0.02
    assert np.abs(got - want).mean() < 0.004


def test_every_frame_stands_alone():
    a, b = Renderer(_patched({})), Renderer(_patched({}))
    for t in (0, 1, 2):
        late = a.step(t)
    assert np.array_equal(late, b.step(2))


def test_scattering_carries_light_into_a_body():
    def inside(bounces, scatter=1.0):
        p = _scene(Patch(size=(96, 54)), bounces=bounces, scatter=scatter, view="field", relief=None, density=30)
        return Renderer(p).step(0)[24:30, 44:52, :3].mean()
    assert inside(1) < inside(4) < inside(8)
    assert inside(8, 0.2) < inside(4)


def test_scattering_neither_makes_nor_loses_light():
    """Matter that absorbs nothing, under a uniform sky, must fill up to exactly the sky's own light."""
    sigma = _empty(12, 16)
    sigma[3:9, 4:12] = 0.4
    light = solve(_empty(12, 16), sigma, _white).sum(0)
    before = light
    for _ in range(60):
        before, light = light, solve(sigma * light / (2 * math.pi), sigma, _white).sum(0)
        assert (light >= before - 1e-4).all() and light.max() < 2 * math.pi * 1.0001
    assert light.min() > 2 * math.pi * 0.995


def test_html_spec_binds_every_sampler_and_never_reads_its_target():
    import re
    (cfg,) = build_spec(_patched({}))["solvers"]
    json.dumps(cfg)
    assert cfg["inputs"] == {"light": "o0", "solid": "o1", "ground": None, "relief": "o2"}
    for ps in cfg["passes"]:
        source = cfg["programs"][ps["prog"]]
        declared = {n.strip() for line in re.findall(r"uniform sampler2D ([^;]+);", source) for n in line.split(",")}
        unused = {n for n in declared if len(re.findall(rf"\b{n}\b", source)) == 1}
        assert declared - unused <= set(ps["tex"]), ps["prog"]
        assert all(ref.split(":")[0] != ps["out"] for ref in ps["tex"].values()), ps["prog"]
        assert len(ps["tex"]) <= 16


def test_radiance_rejects_what_it_cannot_do():
    p = Patch()
    with pytest.raises(TypeError, match="draw the picture there first"):
        Radiance(light=solid(1, 1, 1))
    for bad in (dict(size=(2, 90)), dict(bounces=0), dict(view="albedo")):
        with pytest.raises(ValueError):
            Radiance(light=p.o0, **bad)


# --- venation ---------------------------------------------------------------------------------

def test_veins_are_shortest_paths_that_conserve_flow():
    v = Venation(size=(160, 90), cells=24, seed=2)
    t = v.tree()
    parent, time, flow, order = t["parent"], t["time"], t["flow"], t["order"]
    kids = order[parent[order] >= 0]
    assert len(order) == 24 * 43 and (parent[order] < 0).sum() == 1
    assert (time[kids] > time[parent[kids]]).all()                                # every route leads home
    fed = np.bincount(parent[kids], flow[kids], minlength=len(flow))
    assert np.allclose(flow[order], fed[order] + 1)                               # Murray: r^3 is proportional to flow
    assert flow.max() == len(order)


def test_venation_is_repeatable_and_masked_by_its_outline():
    a, b = (Venation(outline="leaf", size=(160, 90), cells=30, seed=5).array() for _ in range(2))
    assert np.array_equal(a, b) and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
    assert a[45, 3, 2] == 0 and a[45, 77:84, 0].max() > 0.5                                # outside, and on the midrib
    assert not np.array_equal(a, Venation(outline="leaf", size=(160, 90), cells=30, seed=6).array())
    with pytest.raises(ValueError):
        Venation(outline="oak")


def test_growth_starts_at_the_root_and_finishes():
    leaf = src(Venation(outline="leaf", size=(160, 90), cells=30, seed=5))
    none, half, full = (leaf.grow(a).render(0, (160, 90)) for a in (0, .5, 1))
    assert none[..., 0].sum() < half[..., 0].sum() < full[..., 0].sum()
    assert half[60:, :, 0].sum() > 4 * half[:30, :, 0].sum()                      # row 0 is the top
    assert half[..., 1].max() > 0.3 and full[..., 1].max() == 0                   # tips glow only while growing


# --- structural colour --------------------------------------------------------------------------

def test_grating_is_the_diffraction_sum_and_conserves_light():
    x = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
    for disorder in (0, .3, 1):
        height = np.array([np.pi * disorder * (k in LOW) for k in range(16)])
        direct = np.abs(np.exp(1j * (np.arange(16)[:, None] * x + height[:, None])).sum(0)) ** 2 / 16
        assert np.allclose(grating(x, disorder), direct, atol=1e-9)
        assert grating(x, disorder).mean() == pytest.approx(1) == grating(x, disorder, .2).mean()
    assert grating(x, 0).max() == pytest.approx(16)
    assert grating(x, 1).max() <= 2 + 1e-9                                        # the Rudin-Shapiro bound
    assert np.allclose(WAVE_RGB.sum(0), 1)


@pytest.mark.skipif(not GL, reason="no GL context")
@pytest.mark.parametrize("make", [
    lambda: agate(), lambda: agate(1.2, 9, .38, 0, .1, 4), lambda: cells(), lambda: cells(9, 0, 0),
    lambda: src(Venation(size=(160, 90), cells=30)).grow(.6), lambda: src(Venation(size=(160, 90), cells=30)).pulse(.3),
    lambda: fbm(2).tissue(), lambda: fbm(1.2, 2).normalMap(.2, 2).iridesce(.6, .4)])
def test_organic_ops_match_on_gpu(make):
    from hydrapy.backend_gl import GLRenderer
    p = Patch(size=(160, 90))
    make().out(p.o0, patch=p)
    g = GLRenderer(p)
    try:
        g.step(1.0)
        got = g.read_rgba()
    finally:
        g.release()
    assert np.abs(got - Renderer(p).step(1.0)).mean() < 0.004
