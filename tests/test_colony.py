"""Colonies: rules, the life they lead to, its signals, and the pictures of cells and of the rules themselves."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from hydrapy import Colony, Decisions, Fn, Patch, Renderer, ask, src
from hydrapy.colony import KINDS, Tree
from hydrapy.core import Ctx
from hydrapy.export import build_spec


def _gl():
    try:
        from hydrapy.backend_gl import _create_context
        _create_context().release()
        return True
    except Exception:
        return False


GL = _gl()
LIVES = {}


def life(world, **kw):
    key = (world, repr(sorted(kw.items())))
    if key not in LIVES:
        LIVES[key] = Colony(world, seed=2, **kw)
    return LIVES[key]


# --- rules --------------------------------------------------------------------------------------

def test_a_tree_asks_its_questions_in_order():
    t = Tree(ask("is dead", "rest", ask("near stoma > 0", "grow", ask("size<.5", "divide", "become stoma"))), KINDS["plant"], {})
    def go(**senses):
        return t.decide(lambda name: senses[name if isinstance(name, str) else "near"])
    assert go(kind=2)[0] == "rest"
    assert go(kind=0, near=1)[0] == "grow"
    assert go(kind=0, near=0, size=.4)[0] == "divide"
    act, arg, path = go(kind=0, near=0, size=.6)
    assert (act, arg) == ("become", 1) and [t.nodes[i]["text"] for i in path] == ["is dead", "near stoma > 0", "size<.5", "become stoma"]


@pytest.mark.parametrize("rules, message", [
    (("is it raining", "rest", "grow"), "can't read"), (("size = 1", "rest", "grow"), "can't read"),
    (("mood > 1", "rest", "grow"), "no sense 'mood'"), (("is frog", "rest", "grow"), "no kind 'frog'"),
    (("near frog > 1", "rest", "grow"), "no kind 'frog'"), (("size > 1", "explode", "grow"), "no action 'explode'"),
    (("size > 1", "become king", "grow"), "no kind 'king'")])
def test_mistakes_in_rules_are_explained(rules, message):
    with pytest.raises(ValueError, match=message):
        Colony("plant", rules=ask(*rules))


def test_colony_rejects_what_it_cannot_do():
    for kw in (dict(world="moss"), dict(cells=2), dict(cells=9999), dict(weather={"size": [(0, 0)]}), dict(weather={"rain": [(5, 0), (1, 0)]})):
        with pytest.raises(ValueError):
            Colony(**kw)
    with pytest.raises(TypeError):
        Decisions("a tree")


# --- lives ----------------------------------------------------------------------------------------

def test_the_same_seed_lives_the_same_life():
    a, b, c = (Colony("plant", seed=s, seconds=12, cells=30) for s in (4, 4, 5))
    assert a.events == b.events and np.array_equal(a.life.keys, b.life.keys)
    assert a.events != c.events


@pytest.mark.parametrize("world", list(KINDS))
def test_lives_stay_finite_and_within_their_limits(world):
    c = life(world)
    k = c.life.keys
    assert np.isfinite(k).all() and k.shape[1] <= c._args[4]
    assert k[..., 2].min() >= 0 and k[..., 4].max() < len(KINDS[world])
    assert k[..., 5:].min() >= -1e-6 and k[..., 5:].max() <= 1 + 1e-6
    assert [t for t, _, _ in c.events] == sorted(t for t, _, _ in c.events)


def test_pores_do_not_form_side_by_side(monkeypatch):
    from hydrapy.colony import _Life
    become, gaps = _Life._do_become, []

    def watch(self, i, kind):
        others = (self.kind[:self.n] == 1) & (np.arange(self.n) != i)
        if kind == 1 and others.any():
            apart = np.hypot(*(self.pos[:self.n] - self.pos[i]).T) / (self.r[:self.n] + self.r[i])
            gaps.append(apart[others].min())
        become(self, i, kind)
    monkeypatch.setattr(_Life, "_do_become", watch)
    Colony("plant", seed=2).life
    assert len(gaps) > 20 and min(gaps) >= 1.12


def test_drought_kills_and_only_in_a_drought():
    assert all(t > 28 for t, what, _ in life("plant").events if what == "dead")
    wet = life("plant", weather={"drought": [(0, 0)]})
    assert wet.when("dead") is None and wet.when("divide") == life("plant").when("divide")


def test_frogs_hatch_from_eggs_that_have_finished_growing():
    c = life("spawn")
    hatched = [i for _, what, i in c.events if what == "hatch"]
    assert len(hatched) > 10 and len(set(hatched)) == len(hatched)
    spoiled = {i for _, what, i in c.events if what == "spoiled"}
    assert not spoiled & set(hatched)
    assert c.life.counts[-1, 2] == len(hatched)                                # every hatching left one swimmer


def test_the_reef_bleaches_in_heat_and_is_spared_by_less():
    hot = life("coral")
    mild = life("coral", weather={"heat": [(0, 0), (25, 0), (29, .5), (34, .5), (38, 0)]})
    assert hot.when("bleached") > 25 and hot.when("algae") > hot.when("bleached") and hot.when("recover") > 34
    assert mild.when("bleached") is None
    assert 0 < hot.life.counts[-1, 3] < hot.life.counts[-1, 0]                  # some of it comes back


def test_story_names_what_happened():
    text = life("plant").story()
    assert "divide" in text and "drought at its height" in text and text.splitlines()[-1].endswith("dead")


# --- signals ----------------------------------------------------------------------------------------

def test_signals_follow_the_clock():
    now = [0.0]
    c = Colony("plant", seed=2, seconds=24, cells=40, clock=Fn(lambda ctx: now[0]))
    pulse, share, first = c.event("divide"), c.count("cell"), c.when("divide")
    def at(sig, t):
        now[0] = t
        return sig(Ctx())
    assert at(pulse, first - .2) == 0 and at(pulse, first + .06) > .4
    last = max(t for t, what, _ in c.events if what == "divide")
    assert at(pulse, last + .1) > .3 and at(pulse, last + 3) < .01
    assert at(share, 0) < at(share, 20) <= 1 and at(share, 1e9) == at(share, 24)
    with pytest.raises(ValueError):
        c.count("tadpole")


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_signals_read_the_same_in_javascript():
    c = Colony("plant", seed=2, seconds=12, cells=20)
    sig = c.count("cell")
    times = [0, .01, 3.33, 7.5, 11.99, 12.4, 30]
    code = f"console.log(JSON.stringify({json.dumps(times)}.map(function(time){{return {sig.js()}}})))"
    got = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert np.allclose(got, [sig(Ctx(time=t)) for t in times], atol=1e-3)


# --- pictures ----------------------------------------------------------------------------------------

def _patch(make, t):
    p = Patch(size=(160, 90))
    src(make(Fn(lambda ctx: t))).out(p.o0, patch=p)
    return p


PICTURES = [("plant", 14, "colour"), ("plant", 36, "colour"), ("spawn", 12, "colour"), ("spawn", 40, "colour"), ("spawn", 40, "glow"),
            ("coral", 20, "colour"), ("coral", 35, "colour"), ("coral", 35, "data"), ("tree", 20, "colour"), ("tree", 20, "glow")]


def _make(world, view):
    def make(clock):
        c = Colony("plant" if world == "tree" else world, seed=2, clock=clock)
        c = Decisions(c) if world == "tree" else c
        return c if view == "colour" else getattr(c, view)
    return make


@pytest.mark.skipif(not GL, reason="no GL context")
@pytest.mark.parametrize("world, t, view", PICTURES)
def test_gpu_matches_numpy(world, t, view):
    from hydrapy.backend_gl import GLRenderer
    p = _patch(_make(world, view), t)
    g = GLRenderer(p)
    try:
        g.step(1.0)
        got = g.read_rgba()
    finally:
        g.release()
    want = Renderer(p).step(1.0)
    assert want[..., :3].max() > 0.05
    assert np.abs(got - want).mean() < 0.002


def test_any_moment_can_be_drawn_on_its_own():
    c = life("spawn")
    a, b = (Renderer(p) for p in (Patch(size=(96, 54)), Patch(size=(96, 54))))
    for r in (a, b):
        src(c).out(r.patch.o0, patch=r.patch)
    for t in (0, 40, 12):
        jumped = a.step(t)
    assert np.array_equal(jumped, b.step(12))


def test_decisions_keep_count_of_every_answer():
    c = life("plant")
    used, nodes = c.life.used.sum(0), c.tree.nodes
    for i, n in enumerate(nodes):
        if "ask" in n:
            assert used[i] == used[n["yes"]] + used[n["no"]]
    d = Decisions(c)
    thick = d.flow[-1, :, 1]
    assert thick[0] == pytest.approx(1) and np.allclose(thick ** 3, used / used[0], atol=1e-4)
    assert d.flow[4 * 20, [n["text"] == "die" for n in nodes], 1] == 0            # nobody has died before the drought
    letters = d.labels.render()
    assert letters.shape == (720, 1280, 4) and letters[..., 0].max() == 255


def test_html_stores_a_shared_life_once():
    p = Patch(size=(96, 54))
    c = Colony("plant", seed=2, seconds=12, cells=20)
    src(c).add(src(c.glow)).add(src(c.data)).out(p.o0, patch=p)
    spec = build_spec(p)
    json.dumps(spec["solvers"])
    assert len(spec["solvers"]) == 3 and len(spec["blobs"]) == 1
    for cfg in spec["solvers"]:
        assert cfg["tables"]["cells"]["rgba"] in spec["blobs"]
        assert all(ref.split(":")[0] != ps["out"] for ps in cfg["passes"] for ref in ps["tex"].values())
