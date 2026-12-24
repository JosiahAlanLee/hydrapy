"""Colony: cells that decide. Plant tissue, frogspawn and coral, each cell asking itself the same few questions.

    skin = Colony("plant", seed=2)
    src(skin).out(o1)                         # the cells: rgb = colour, alpha = height
    src(skin.glow).out(o0)                    # a flash wherever something happens
    print(skin.story())                       # what happened, and when

Every half second or so a cell walks down a tree of questions and does what it finds at the end::

    rules = ask("drought > .6",
                ask("chance < .05", "die", "rest"),
                ask("size < 1", "grow", "divide"))
    Colony("plant", rules=rules, weather={"drought": [(0, 0), (20, 0), (25, 1)]})

A question is ``"sense > number"``, ``"sense < number"`` or ``"is kind"``. ``ask(question, yes, no)`` nests to any depth.
``Decisions(colony)`` draws the tree, with light running along the branches that are being used.

Senses: ``chance`` (a new random number, 0..1, for every question), ``age`` (seconds), ``size`` (1 = full grown),
``stage`` (development, 0..1), ``crowd`` (cells touching), ``near <kind>`` (touching cells of a kind), ``light`` (1 = nothing above),
``height`` (0 bottom .. 1 top), ``room`` (share of the colony's cells still unused), ``generation``, and the name of any ``weather``
curve. Actions: ``rest grow divide develop hatch extend fork bud recover die`` and ``become <kind>``.

The whole life is worked out once (a second or two) and kept, so ``clock`` can run forwards, backwards or from a CV,
and any frame can be drawn on its own. What happened is also available as signals: ``event("divide")`` (an envelope per event),
``count("stoma")`` (share of the colony), ``weather("drought")``. NumPy, GL and HTML (WebGL2).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from .passes import PassTexture
from .signals import Signal, Time, _num, as_signal

DT = 1 / 20                    # simulation step, story seconds
KEYS = 4                       # stored moments per story second
CURVES = 20                    # samples a second in event and count signals

KINDS = {"plant": ("cell", "stoma", "dead"),
         "spawn": ("egg", "spoiled", "tadpole", "husk"),
         "coral": ("polyp", "tip", "bleached", "algae")}
ACTIONS = ("rest", "grow", "divide", "develop", "hatch", "extend", "fork", "bud", "recover", "die")
SENSES = ("chance", "age", "size", "stage", "crowd", "light", "height", "room", "generation")


# ---------------------------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Ask:
    question: str
    yes: Union["Ask", str]
    no: Union["Ask", str]


def ask(question: str, yes, no) -> Ask:
    """One question with two answers; each answer is an action or another ``ask``."""
    q = " ".join(str(question).split())
    if not re.fullmatch(r"is \w+|(near \w+|\w+) ?[<>] ?-?(\d+\.?\d*|\.\d+)", q):
        raise ValueError(f"can't read the question {question!r}: use 'sense > number', 'sense < number' or 'is kind'")
    for a in (yes, no):
        if not isinstance(a, (Ask, str)):
            raise TypeError("an answer is an action ('grow', 'become stoma', ...) or another ask(...)")
    return Ask(q, yes, no)


class Tree:
    """A rule tree as flat nodes, in the order a reader meets them. Node 0 is the first question."""

    def __init__(self, rules, kinds, weather):
        self.nodes: list[dict] = []
        self._read(rules, None, None, kinds, weather, 0)
        if len(self.nodes) > 120:
            raise ValueError("a rule tree can have at most 120 questions and answers")

    def _read(self, rule, parent, side, kinds, weather, depth):
        i = len(self.nodes)
        node = {"parent": parent, "side": side, "depth": depth}
        self.nodes.append(node)
        if isinstance(rule, Ask):
            node["text"] = rule.question
            is_, near = re.fullmatch(r"is (\w+)", rule.question), re.match(r"near (\w+)", rule.question)
            for m in (is_, near):
                if m and m[1] not in kinds:
                    raise ValueError(f"no kind {m[1]!r} here; there are {', '.join(kinds)}")
            if is_:
                node["ask"] = ("is", kinds.index(is_[1]), None)
            else:
                name, op, value = re.fullmatch(r"(near \w+|\w+) ?([<>]) ?(.+)", rule.question).groups()
                if not near and name not in SENSES and name not in weather:
                    raise ValueError(f"no sense {name!r}; there are {', '.join((*SENSES, *weather))} and 'near <kind>'")
                node["ask"] = (("near", kinds.index(near[1])) if near else name, op, float(value))
            node["yes"] = self._read(rule.yes, i, "yes", kinds, weather, depth + 1)
            node["no"] = self._read(rule.no, i, "no", kinds, weather, depth + 1)
        else:
            act = " ".join(rule.split())
            become = re.fullmatch(r"become (\w+)", act)
            if become and become[1] not in kinds:
                raise ValueError(f"no kind {become[1]!r} here; there are {', '.join(kinds)}")
            if not become and act not in ACTIONS:
                raise ValueError(f"no action {act!r}; there are {', '.join(ACTIONS)} and 'become <kind>'")
            node["text"] = act
            node["act"] = ("become", kinds.index(become[1])) if become else (act, None)
        return i

    def decide(self, sense) -> tuple:
        """(action, argument, nodes visited); ``sense(name)`` returns a number."""
        i, path = 0, [0]
        while "ask" in self.nodes[i]:
            name, op, value = self.nodes[i]["ask"]
            if name == "is":
                yes = sense("kind") == op
            else:
                v = sense(name)
                yes = v > value if op == ">" else v < value
            i = self.nodes[i]["yes" if yes else "no"]
            path.append(i)
        return (*self.nodes[i]["act"], path)


PLANT_RULES = ask("is dead", "rest",
                  ask("drought > .55",
                      ask("chance < .009", "die", "rest"),
                      ask("size < 1", "grow",
                          ask("room > .04", "divide",
                              ask("is stoma", "rest",
                                  ask("near stoma > 0", "rest",
                                      ask("chance < .14", "become stoma", "rest")))))))
SPAWN_RULES = ask("is tadpole", "rest",
                  ask("is spoiled", "rest",
                      ask("near spoiled > 0",
                          ask("chance < .005", "become spoiled", "develop"),
                          ask("stage > .98", "hatch",
                              ask("chance < .0009", "become spoiled", "develop")))))
CORAL_RULES = ask("is algae",
                  ask("heat > .2", "rest",
                      ask("near polyp > 1",
                          ask("chance < .0045", "recover", "rest"), "rest")),
                  ask("is bleached",
                      ask("heat > .4",
                          ask("near algae > 0",
                              ask("chance < .022", "become algae", "rest"),
                              ask("chance < .003", "become algae", "rest")),
                          ask("chance < .14", "recover", "rest")),
                      ask("heat > .6",
                          ask("near bleached > 0",
                              ask("chance < .34", "become bleached", "rest"),
                              ask("chance < .006", "become bleached", "rest")),
                          ask("is tip",
                              ask("size < .95", "grow",
                                  ask("crowd > 5", "become polyp",
                                      ask("chance < .20", "fork", "extend"))),
                              ask("light > .6",
                                  ask("chance < .004", "bud", "grow"), "grow")))))

PRESETS = {
    "plant": dict(rules=PLANT_RULES, cells=150, size=0.072, seconds=48.0, every=0.45,
                  weather={"drought": [(0, 0), (27, 0), (33, 1), (38, 1), (42, 0)]}),
    "spawn": dict(rules=SPAWN_RULES, cells=120, size=0.115, seconds=48.0, every=0.4,
                  weather={"warmth": [(0, .8), (20, 1), (48, 1)]}),
    "coral": dict(rules=CORAL_RULES, cells=460, size=0.023, seconds=60.0, every=0.22,
                  weather={"heat": [(0, 0), (25, 0), (29, 1), (34, 1), (38, 0)]}),
}


# ---------------------------------------------------------------------------------------------
# the simulation
# ---------------------------------------------------------------------------------------------

def _curve(points, t):
    p = np.asarray(points, float)
    return np.interp(t, p[:, 0], p[:, 1])


class _Life:
    """One run of a colony. ``keys`` (moments, cells, 8): x y r angle | kind health stage glow."""

    def __init__(self, world, tree, weather, seconds, cells, size, every, aspect, seed):
        self.world, self.tree, self.weather, self.seconds = world, tree, weather, seconds
        self.limit, self.size, self.every, self.aspect = cells, size, every, aspect
        self.rng = np.random.default_rng(seed)
        self.kinds = KINDS[world]
        self.n = 0
        self.pos, self.vel = np.zeros((cells, 2)), np.zeros((cells, 2))
        self.r, self.goal, self.angle, self.health = (np.zeros(cells) for _ in range(4))
        self.stage, self.glow, self.busy, self.born, self.next = (np.zeros(cells) for _ in range(5))
        self.kind, self.generation, self.root = (np.zeros(cells, int) for _ in range(3))
        self.live = np.zeros(cells, bool)
        self.first = np.zeros((cells, 2))
        self.events: list = []
        self.used = np.zeros((int(seconds * CURVES) + 1, len(tree.nodes)), np.float32)
        self.t = 0.0
        self._run()

    # -- helpers ----------------------------------------------------------------------
    def add(self, x, y, r, kind=0, angle=None, parent=None, stage=0.0):
        if self.n >= self.limit:
            return None
        i = self.n
        self.n += 1
        self.pos[i] = self.first[i] = x, y
        self.r[i], self.kind[i], self.stage[i] = r, kind, stage
        self.goal[i] = max(r, 0.35 * self.size)
        self.angle[i] = self.rng.uniform(0, 2 * np.pi) if angle is None else angle
        self.health[i], self.live[i], self.born[i] = 1.0, True, self.t
        self.next[i] = self.t + self.rng.uniform(0.3, 1.0) * self.every
        self.root[i] = i if parent is None else self.root[parent]
        self.generation[i] = 0 if parent is None else self.generation[parent] + 1
        return i

    def log(self, name, i, flash=1.0):
        self.events.append((round(self.t, 3), name, int(i)))
        self.glow[i] = max(self.glow[i], flash)

    def _touch(self):
        n = self.n
        d = self.pos[None, :n] - self.pos[:n, None]
        dist = np.sqrt((d * d).sum(-1)) + 1e-9
        reach = self.r[:n, None] + self.r[None, :n]
        both = self.live[:n, None] & self.live[None, :n]
        np.fill_diagonal(both, False)
        return d, dist, reach, both

    # -- start --------------------------------------------------------------------------
    def _begin(self):
        if self.world == "plant":
            for k in range(3):
                a = 2.1 * k + self.rng.uniform(0, 1)
                self.add(0.05 * math.cos(a), 0.05 * math.sin(a), 0.7 * self.size)
        elif self.world == "coral":
            for x in np.linspace(-0.66, 0.66, 6) * self.aspect / 1.78 + self.rng.uniform(-.05, .05, 6):
                self.add(x, -0.47, self.size, 1, math.pi / 2)

    def _lay(self):
        """Frogspawn arrives in one clutch over the first five seconds."""
        eggs = int(self.limit * 0.45)
        while self.n < min(eggs, int(self.t / 5 * eggs) + 1) and self.t < 6:
            a = self.rng.uniform(0, 2 * np.pi)
            i = self.add(0.06 * math.cos(a) - .1 + .04 * self.t, 0.05 * math.sin(a), 0.25 * self.size)
            self.goal[i] = self.size * self.rng.uniform(0.88, 1.08)
            self.angle[i] = self.rng.normal(0, 0.12)     # the dark, sun-warmed half of an egg floats uppermost
            self.log("lay", i, 0.5)

    # -- deciding -------------------------------------------------------------------------
    def _decide(self, touching, now):
        n = self.n
        awake = self.live[:n] & (self.next[:n] <= self.t) & (self.busy[:n] <= 0)
        if self.world == "spawn":
            awake &= self.kind[:n] != 3                  # an empty egg case has nothing left to decide
        due = np.flatnonzero(awake)
        tick = min(int(self.t * CURVES), len(self.used) - 1)
        for i in due:
            self.next[i] = self.t + self.every * self.rng.uniform(0.8, 1.2)
            near = touching[i]

            def sense(name, i=i, near=near):
                if name == "kind": return self.kind[i]
                if name == "chance": return self.rng.random()
                if name == "age": return self.t - self.born[i]
                if name == "size": return self.r[i] / self.size + 0.03
                if name == "stage": return self.stage[i]
                if name == "crowd": return int(near.sum())
                if name == "height": return self.pos[i, 1] + 0.5
                if name == "room": return 1 - self.n / self.limit
                if name == "generation": return self.generation[i]
                if name == "light":
                    d = self.pos[:n] - self.pos[i]
                    above = self.live[:n] & (d[:, 1] > 1.5 * self.r[i]) & (np.abs(d[:, 0]) < 0.35 * d[:, 1])
                    return 1 / (1 + 0.08 * above.sum())
                if isinstance(name, tuple): return int((self.kind[:len(near)][near] == name[1]).sum())
                return now[name]

            act, arg, path = self.tree.decide(sense)
            self.used[tick, path] += 1
            getattr(self, "_do_" + act)(i, arg)

    def _do_rest(self, i, _):
        pass

    def _do_grow(self, i, _):
        tip = self.world == "coral" and self.kind[i] == 1
        top, step = (1.0, 0.14) if self.world != "coral" else (1.0, 0.15) if tip else (1.6, 0.006)
        self.goal[i] = min(self.goal[i] + step * self.size, top * self.size)

    def _do_become(self, i, kind):
        if self.kind[i] != kind:
            self.kind[i] = kind
            quiet = self.world == "coral" and self.kinds[kind] == "polyp"
            if not quiet:
                self.log(self.kinds[kind], i)

    def _do_recover(self, i, _):
        self.kind[i] = 0
        self.log("recover", i)

    def _do_die(self, i, _):
        if self.world == "plant":
            self._do_become(i, 2)
        else:
            self.live[i] = False
            self.log("die", i)

    def _do_divide(self, i, _):
        if self.n < self.limit:
            self.busy[i] = 1.6                      # the nucleus parts, a new wall is laid, then the halves separate
            self.stage[i] = 0.0

    def _split(self, i):
        ax = np.array([math.cos(self.angle[i]), math.sin(self.angle[i])])
        r = self.r[i]
        j = self.add(*(self.pos[i] - 0.36 * r * ax), 0.74 * r, self.kind[i], self.angle[i], i)
        self.stage[i] = 0.0
        if j is None:
            return
        self.pos[i] += 0.36 * r * ax
        self.r[i] = self.goal[i] = self.goal[j] = 0.74 * r
        self.generation[i] += 1
        for k in (i, j):                             # the next wall crosses this one
            self.angle[k] += math.pi / 2 + self.rng.normal(0, 0.35)
        self.log("divide", i, 0.8)
        self.glow[j] = 0.8

    def _do_develop(self, i, _):
        self.stage[i] = min(self.stage[i] + 0.0125 * self.now.get("warmth", 1.0) * (1 + 0.25 * math.sin(i * 2.4)), 1.0)

    def _do_hatch(self, i, _):
        if self.world != "spawn" or self.kind[i] != 0:
            return
        j = self.add(*self.pos[i], 0.62 * self.r[i], 2, None, i, 1.0)
        if j is not None:
            self.goal[j] = 0.62 * self.size
            self.kind[i] = 3
            self.log("hatch", i)

    def _do_extend(self, i, _, turn=0.0):
        """A coral tip builds the next step of the branch: towards light and open water, away from its neighbours."""
        n = self.n
        d = self.pos[i] - self.pos[:n]
        dist = np.hypot(*d.T) + 1e-6
        other = self.live[:n] & (dist < 7 * self.size) & (dist > 1.5 * self.size) & (self.kind[:n] != 1)
        push = (d[other] / dist[other, None] ** 2).sum(0) * self.size if other.any() else np.zeros(2)
        a = self.angle[i] + turn
        want = np.array([math.cos(a), math.sin(a)]) * 1.6 + np.array([0, 0.55]) + 0.9 * push + self.rng.normal(0, 0.32, 2)
        a = math.atan2(want[1], want[0])
        x, y = self.pos[i] + 1.15 * self.size * np.array([math.cos(a), math.sin(a)])
        if abs(x) > 0.5 * self.aspect - self.size or y > 0.44 or y < -0.49:
            self.kind[i] = 0
            return None
        j = self.add(x, y, 0.5 * self.size, 1, a, i)
        if j is not None:
            self.glow[j] = 0.35
        self.kind[i] = 0
        return j

    def _do_fork(self, i, _):
        t = self.rng.uniform(0.5, 0.95)
        if self._do_extend(i, None, t) is not None and self._do_extend(i, None, -t) is not None:
            self.log("fork", i, 0.7)

    def _do_bud(self, i, _):
        if self.n < self.limit:
            a, self.angle[i] = self.angle[i], self.angle[i] + self.rng.choice([-1.2, 1.2])
            if self._do_extend(i, None) is not None:
                self.log("bud", i, 0.7)
            self.angle[i] = a

    # -- moving ----------------------------------------------------------------------------
    def _move(self, d, dist, reach, both):
        n = self.n
        if self.world == "coral":
            return
        jelly = np.ones((n, n))
        if self.world == "spawn":                    # a swimmer brushes past; the clutch barely notices
            swim = self.kind[:n] == 2
            jelly[swim[:, None] ^ swim[None]] = 0.0
            jelly[swim[:, None] & swim[None]] = 0.5
        gap = np.where(both, reach * 0.93 - dist, 0.0)
        pull = np.where(gap > 0, gap, np.where(gap > -0.35 * reach, 0.25 * gap, 0.0)) * jelly
        f = -(d / dist[..., None] * pull[..., None]).sum(1)
        p = self.pos[:n]
        if self.world == "plant":
            f -= 0.012 * p / np.array([self.aspect, 1.0])
        else:
            still = self.kind[:n] != 2
            f[still] -= 0.02 * p[still] * np.array([0.6, 1.4])
        step = np.clip(6.0 * f * DT * 1.6, -0.3 * self.size, 0.3 * self.size)
        self.pos[:n] += step * self.live[:n, None]
        if self.world == "spawn":
            for i in np.flatnonzero((self.kind[:n] == 2) & self.live[:n]):
                age = self.t - self.born[i]
                home = math.atan2(-self.pos[i, 1], -self.pos[i, 0])
                far = max(abs(self.pos[i, 0]) / (0.46 * self.aspect), abs(self.pos[i, 1]) / 0.44)
                wander = 1.3 * math.sin(0.9 * self.t + 2.1 * i) + 0.8 * math.sin(2.3 * self.t + i)
                if far > 0.9:
                    off = (home - self.angle[i] - math.pi + math.pi) % (2 * math.pi) - math.pi
                    wander = 2.6 * off * min(1.0, (far - 0.9) * 8)
                self.angle[i] += wander * DT
                go = 0.11 * min(age / 1.5, 1.0) * (0.75 + 0.35 * math.sin(3.1 * self.t + i))
                self.pos[i] += DT * go * np.array([math.cos(self.angle[i]), math.sin(self.angle[i])])

    # -- the run ------------------------------------------------------------------------------
    def _run(self):
        steps = int(round(self.seconds / DT))
        every = int(round(1 / (KEYS * DT)))
        self._begin()
        frames, counts = [], []
        for s in range(steps + 1):
            self.t = s * DT
            self.now = {k: float(_curve(v, self.t)) for k, v in self.weather.items()}
            if self.world == "spawn":
                self._lay()
            near = self._touch()
            d, dist, reach, both = near
            self._decide(both & (dist < 1.12 * reach), self.now)
            if self.n != len(dist):
                d, dist, reach, both = self._touch()
            n = self.n
            self._move(d, dist, reach, both)
            ease = 1 - math.exp(-DT * 3.0)
            self.r[:n] += (self.goal[:n] - self.r[:n]) * ease
            pale = np.isin(self.kind[:n], (2, 3)) if self.world != "plant" else self.kind[:n] == 2
            if self.world == "spawn":
                pale = self.kind[:n] == 3
            self.health[:n] += (np.where(pale, 0.0, 1.0) - self.health[:n]) * (1 - math.exp(-DT * 0.9))
            self.glow[:n] *= math.exp(-DT * 2.2)
            for i in np.flatnonzero(self.busy[:n] > 0):
                self.busy[i] -= DT
                self.stage[i] = min(1 - self.busy[i] / 1.6, 1.0)
                if self.busy[i] <= 0:
                    self._split(i)
            if s % every == 0:
                k = np.zeros((self.limit, 8), np.float32)
                k[:, :2], k[:, 2], k[:, 3] = self.pos, self.r * self.live, self.angle
                k[:, 4], k[:, 5], k[:, 7] = self.kind, self.health, self.glow
                k[:, 6] = self.stage if self.world != "coral" else (self.root * 0.381966) % 1.0
                frames.append(k)
            if s % int(round(1 / (CURVES * DT))) == 0:
                counts.append(np.bincount(self.kind[:self.n][self.live[:self.n]], minlength=len(self.kinds)))
        keys = np.stack(frames)
        for i in range(self.limit):                    # before a cell exists, it waits unseen where it will be born
            alive = np.flatnonzero(keys[:, i, 2] > 0)
            if len(alive):
                keys[:alive[0], i, :2], keys[:alive[0], i, 3:7] = self.first[i], keys[alive[0], i, 3:7]
        self.keys = keys[:, :max(self.n, 1)]
        self.counts = np.array(counts, np.float32)


# ---------------------------------------------------------------------------------------------
# signals from a story
# ---------------------------------------------------------------------------------------------

class StoryCurve(Signal):
    """Values sampled along a colony's story, read at its clock (held at both ends)."""

    def __init__(self, values, clock):
        self.values, self.clock = np.asarray(values, float), clock

    def value(self, ctx):
        x = float(self.clock(ctx)) * CURVES
        return float(np.interp(x, np.arange(len(self.values)), self.values)) if math.isfinite(x) else float(self.values[0])

    def js(self):
        table = "[" + ",".join(_num(round(float(v), 4)) for v in self.values) + "]"
        return ("(function(x,k){x=Math.max(0,Math.min(k.length-1,x));var i=Math.min(k.length-2,Math.floor(x));"
                f"return k[i]+(k[i+1]-k[i])*(x-i);}})(({self.clock.js()})*{CURVES},{table})")


class Colony(PassTexture):
    _counter = 0
    pace = 1.0                 # story seconds per real second for colonies made without a clock

    def __init__(self, world: str = "plant", rules: Optional[Ask] = None, weather: Optional[dict] = None,
                 seconds: Optional[float] = None, cells: Optional[int] = None, size: Optional[float] = None,
                 every: Optional[float] = None, aspect: float = 16 / 9, seed: int = 0, clock=None, stress=None):
        """``world``: "plant", "spawn" or "coral" (how cells look and move). ``weather``: {name: [(second, value), ...]}, senses
        shared by every cell. ``cells``: the most there can ever be. ``size``: a full-grown cell's radius in screen heights.
        ``clock``: story seconds (default: real time, starting over at the end;
        ``Colony.pace = 4`` beforehand runs every story four times as fast). ``stress``: how far plant cells shrink from
        their walls, 0..1 (default: the drought)."""
        if world not in KINDS:
            raise ValueError(f"no world {world!r}; there are {', '.join(KINDS)}")
        p = dict(PRESETS[world])
        given = dict(rules=rules, weather=weather, seconds=seconds, cells=cells, size=size, every=every)
        p.update({k: v for k, v in given.items() if v is not None})
        if not 4 <= int(p["cells"]) <= 640 or not 1 <= p["seconds"] <= 600 or not 0.005 <= p["size"] <= 0.5 or not p["every"] >= DT:
            raise ValueError("Colony needs cells in 4..640, seconds in 1..600, size in 0.005..0.5 and every >= 0.05")
        for name, points in p["weather"].items():
            if not re.fullmatch(r"\w+", name) or name in SENSES or name in KINDS[world]:
                raise ValueError(f"weather needs a one-word name that isn't already a sense or a kind, not {name!r}")
            if len(points) < 1 or any(b[0] < a[0] for a, b in zip(points, points[1:])):
                raise ValueError(f"weather {name!r} is a list of (second, value) in time order")
        self.world, self.weather_points, self.seconds = world, p["weather"], float(p["seconds"])
        self.kinds, self.tree = KINDS[world], Tree(p["rules"], KINDS[world], p["weather"])
        self._args = (world, self.tree, p["weather"], self.seconds, int(p["cells"]), float(p["size"]), float(p["every"]), float(aspect), int(seed))
        self.clock = as_signal(clock) if clock is not None else (Time() * float(self.pace)) % self.seconds
        self.stress = as_signal(stress) if stress is not None else (self.weather("drought") if "drought" in p["weather"] else as_signal(0.0))
        self._life = None
        self._setup("colour")
        self.glow, self.data = _View(self, "glow"), _View(self, "data")

    def _setup(self, view):
        Colony._counter += 1
        self.view, self.name = view, f"colony{Colony._counter}"
        self.inputs, self.params = {}, {"clock": self.clock, "stress": self.stress}
        self._seen = self._picture = None

    @property
    def life(self) -> _Life:
        if self._life is None:
            self._life = _Life(*self._args)
        return self._life

    # -- the story -----------------------------------------------------------------------
    @property
    def events(self) -> list:
        """[(second, what, cell)] in order."""
        return self.life.events

    def event(self, name: str, decay: float = 0.35) -> Signal:
        """An envelope that jumps up whenever ``name`` happens; several at once add up, to at most 1."""
        out, k = np.zeros(int(self.seconds * CURVES) + 1), math.exp(-1 / (CURVES * max(decay, 1e-3)))
        hits = np.zeros(len(out))
        for t, what, _ in self.events:
            if what == name:
                hits[min(int(t * CURVES), len(out) - 1)] += 1
        level = 0.0
        for i, h in enumerate(hits):
            level = min(level * k + 0.6 * h, 1.0)
            out[i] = level
        return StoryCurve(out, self.clock)

    def count(self, kind: str) -> Signal:
        """The living cells of a kind, as a share of all the cells there can be."""
        if kind not in self.kinds:
            raise ValueError(f"no kind {kind!r}; there are {', '.join(self.kinds)}")
        return StoryCurve(self.life.counts[:, self.kinds.index(kind)] / self._args[4], self.clock)

    def weather(self, name: str) -> Signal:
        if name not in self.weather_points:
            raise ValueError(f"no weather {name!r}; there is {', '.join(self.weather_points) or 'none'}")
        return StoryCurve(_curve(self.weather_points[name], np.arange(int(self.seconds * CURVES) + 1) / CURVES), self.clock)

    def when(self, name: str, nth: int = 1) -> Optional[float]:
        """The story second at which something happens for the nth time, or None."""
        times = [t for t, what, _ in self.events if what == name]
        return times[nth - 1] if len(times) >= nth else None

    def story(self) -> str:
        """A plain chronicle: when each kind of event began, how often it came, and who is left."""
        lines = []
        for name in dict.fromkeys(what for _, what, _ in self.events):
            times = [t for t, what, _ in self.events if what == name]
            more = f", {len(times)} times until {times[-1]:.1f} s" if len(times) > 1 else ""
            lines.append((times[0], f"{times[0]:5.1f} s  {name}{more}"))
        for name, points in self.weather_points.items():
            peak = max(points, key=lambda p: p[1])
            if len({v for _, v in points}) > 1:
                lines.append((peak[0], f"{peak[0]:5.1f} s  {name} at its height ({peak[1]:g})"))
        last = self.life.counts[-1].astype(int)
        end = ", ".join(f"{n} {k}" for n, k in zip(last, self.kinds) if n)
        return "\n".join([text for _, text in sorted(lines)] + [f"{self.seconds:5.1f} s  the end: {end}"])

    # -- drawing ----------------------------------------------------------------------------
    def plan(self) -> dict:
        from .colony_look import ids_glsl, look_glsl
        keys = self.life.keys
        k, n = keys.shape[:2]
        ints = {"COUNT": n, "MOMENTS": k, "VIEW": ("colour", "glow", "data").index(self.view)}
        return {"targets": {"ids": {"w": 320, "h": 180, "n": 1}, "view": {"frame": True, "n": 1}},
                "tables": {"cells": {"w": 2 * n, "h": k, "data": keys.reshape(k, 2 * n, 4)}},
                "programs": {"ids": ids_glsl(self.world), "look": look_glsl(self.world)},
                "passes": [{"prog": "ids", "out": "ids", "ints": ints, "tex": {"cellsT": "#cells"}},
                           {"prog": "look", "out": "view", "ints": ints, "tex": {"cellsT": "#cells", "idsT": "ids:0"}}]}

    def advance_np(self, env, t):
        from .colony_look import draw
        key = (env.ctx.frame, env.ctx.time, env.w, env.h)
        if self._seen != key:
            p = self.values(env.ctx)
            self._picture = draw(self.world, self.view, self.life.keys, p["clock"], p["stress"], env.ctx.time, env.w, env.h)
            self._seen = key
        return self._picture


class _View(Colony):
    """The same colony, drawn another way (``colony.glow``, ``colony.data``)."""

    def __init__(self, colony, view):
        self.of, self.world, self.clock, self.stress = colony, colony.world, colony.clock, colony.stress
        self._setup(view)

    @property
    def life(self):
        return self.of.life
