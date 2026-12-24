"""Venation: leaf veins, river deltas and mycelium as the shortest paths of a random landscape.

    leaf = Venation(outline="leaf", seed=3)
    src(leaf).grow(Lfo(0.05, "saw", lo=0, hi=1)).out(o0)

Every step between neighbouring cells of a jittered grid costs a random time (Gamma distributed, mean 1). The vein
tree is the set of fastest routes from the ``roots`` to every cell: first-passage percolation (Hammersley and Welsh,
1965), solved with Dijkstra's algorithm. Two manuscripts in github.com/openai/math say why this is a sound way to
grow something that should not look like a grid: for Gamma costs of any ``shape`` the spreading front has no corners,
and for exponential costs (``shape=1``) no flat sides either; and no route runs through the plane for ever without
ending, so everything stays a finite, rooted tree. (AI-written proofs, still being checked by mathematicians.)

Widths follow Murray's law: the cube of a vein's radius is proportional to the tissue it feeds, so every fork conserves
r^3. With ``outline="leaf"`` a fast ``midrib`` runs up the middle; side veins leave it at the angle that minimises
travel time, so ``midrib`` sets the angle (0.2: nearly square to it, 0.7: swept forward).

The picture is data for other ops: red = vein height, green = when growth arrives (0..1), blue = tissue (0 outside the outline,
0.15 beside a vein, 1 in the middle of an areole). It is computed once and is a still image to every backend, HTML
export included; ``.grow(amount)`` animates it.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .core import Texture


def leaf_outline(x, y):
    """A pointed oval, signed: positive inside. x, y in screen heights from the centre, tip up."""
    t = np.clip((y + 0.44) / 0.88, 0.0, 1.0)
    return 0.62 * np.maximum(np.sin(np.pi * t ** 0.8), 0) ** 0.9 * (1 - 0.45 * t) - np.abs(x)


class Venation(Texture):
    _counter = 0

    def __init__(self, outline="frame", roots=None, size=(960, 540), cells: int = 90, shape: float = 1.0,
                 midrib: float = 0.35, width: float = 0.016, finest: int = 3, smooth: int = 4, seed: int = 0):
        """``outline``: "frame", "leaf" or a function (x, y in screen heights from the centre) -> positive inside.
        ``roots``: [(x, y)] in 0..1, y up. ``cells``: grid cells up the screen. ``shape``: 1 = wild, 10 = orderly.
        ``width``: radius of the thickest vein in screen heights. ``finest``: smallest number of cells a drawn vein feeds."""
        if outline not in ("frame", "leaf") and not callable(outline):
            raise ValueError("outline must be 'frame', 'leaf' or a function (x, y) -> positive inside")
        if not 8 <= int(cells) <= 256 or not shape > 0 or not 0 < midrib <= 1:
            raise ValueError("Venation needs cells in 8..256, shape > 0 and midrib in (0, 1]")
        self.size, self.cells, self.shape, self.midrib = (int(size[0]), int(size[1])), int(cells), float(shape), float(midrib)
        self.outline, self.width, self.finest = outline, float(width), max(int(finest), 1)
        self.smooth, self.seed = int(smooth), int(seed)
        self.roots = [(0.5, 0.06)] if roots is None else [tuple(map(float, r)) for r in roots]
        Venation._counter += 1
        self.name = f"venation{Venation._counter}"
        self._array = self._tree = None

    def _inside(self, x, y):
        if self.outline == "frame":
            return np.ones(np.shape(x), np.float32)
        return np.asarray((leaf_outline if self.outline == "leaf" else self.outline)(x, y), np.float32)

    def tree(self) -> dict:
        """pos (n, 2) in screen heights from the centre, parent (n,), time (n,), flow (n,) = cells fed, order (n,)."""
        if self._tree is not None:
            return self._tree
        rng = np.random.default_rng(self.seed)
        aspect, gh = self.size[0] / self.size[1], self.cells
        gw = int(round(gh * aspect))
        gy, gx = np.mgrid[0:gh, 0:gw]
        jitter = rng.uniform(-0.38, 0.38, (2, gh, gw))
        rib = self.outline == "leaf"
        mid = np.abs(gx - (gw - 1) // 2) == 0
        if rib:
            jitter[0][mid] = 0.0
        x, y = ((gx + 0.5 + jitter[0]) / gh - aspect / 2).ravel(), ((gy + 0.5 + jitter[1]) / gh - 0.5).ravel()
        live = (self._inside(x, y) > 0).ravel()
        mid = mid.ravel()
        n = gw * gh
        cost = {}
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):                 # one draw per undirected edge
            cost[(dx, dy)] = rng.gamma(self.shape, 1.0 / self.shape, n)
        near = [(dx, dy, dy * gw + dx) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        time, parent = np.full(n, np.inf), np.full(n, -1)
        done, order, heap = np.zeros(n, bool), [], []
        for rx, ry in self.roots:
            px, py = (rx - 0.5) * aspect, ry - 0.5
            d = (x - px) ** 2 + (y - py) ** 2
            i = int(np.argmin(np.where(live, d, np.inf)))
            if not live[i]:
                raise ValueError("the outline leaves no room for veins")
            time[i] = 0.0
            heapq.heappush(heap, (0.0, i))
        while heap:
            t, i = heapq.heappop(heap)
            if done[i]:
                continue
            done[i] = True
            order.append(i)
            cx, cy = i % gw, i // gw
            for dx, dy, step in near:
                if not (0 <= cx + dx < gw and 0 <= cy + dy < gh):
                    continue
                j = i + step
                if done[j] or not live[j]:
                    continue
                key, at = ((dx, dy), i) if (dx, dy) in cost else ((-dx, -dy), j)
                # a floor keeps every step a little costly, so routes stay reasonably straight
                w = (0.25 + 0.75 * cost[key][at]) * math.hypot(x[j] - x[i], y[j] - y[i])
                if rib and mid[i] and mid[j]:
                    w *= 0.6 * self.midrib
                if t + w < time[j]:
                    time[j], parent[j] = t + w, i
                    heapq.heappush(heap, (t + w, j))
        order = np.array(order)
        flow = np.zeros(n)
        flow[order] = 1.0
        heavy, best = np.full(n, -1), np.zeros(n)
        for i in order[::-1]:
            p = parent[i]
            if p >= 0:
                flow[p] += flow[i]
                if flow[i] > best[p]:
                    best[p], heavy[p] = flow[i], i
        pos = np.stack([x, y], -1)
        inner = order[(parent[order] >= 0) & (heavy[order] >= 0)]
        for _ in range(self.smooth):
            pos[inner] = 0.5 * pos[inner] + 0.25 * (pos[parent[inner]] + pos[heavy[inner]])
        self._tree = {"pos": pos, "parent": parent, "time": time, "flow": flow, "order": order}
        return self._tree

    def array(self) -> np.ndarray:
        """float32 RGBA, row 0 = bottom."""
        if self._array is not None:
            return self._array
        tr = self.tree()
        W, H = self.size
        pos, parent, flow = tr["pos"], tr["parent"], tr["flow"]
        last = tr["time"][tr["order"]].max() or 1.0
        px = np.stack([(pos[:, 0] + W / H / 2) * H, (pos[:, 1] + 0.5) * H], -1)
        radius = self.width * H * (flow / flow.max()) ** (1 / 3)
        height, when = np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
        near2, seed = np.full((H, W), np.inf, np.float32), np.full((H, W, 2), -1e6, np.float32)
        for i in tr["order"]:
            p = parent[i]
            if p < 0 or flow[i] < self.finest:
                continue
            a, b, ra, rb = px[p], px[i], radius[i] * 0.5 + radius[p] * 0.5 if flow[p] < 1.5 * flow[i] else radius[i], radius[i]
            pad = max(ra, rb, 0.5) + 1.5
            x0, x1 = int(max(min(a[0], b[0]) - pad, 0)), int(min(max(a[0], b[0]) + pad + 1, W))
            y0, y1 = int(max(min(a[1], b[1]) - pad, 0)), int(min(max(a[1], b[1]) + pad + 1, H))
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
            d = b - a
            s = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
            dist = np.hypot(xx - a[0] - s * d[0], yy - a[1] - s * d[1])
            r = ra + (rb - ra) * s
            cover = np.clip(r + 0.5 - dist, 0, 1) * np.minimum(1.0, 0.35 + r)       # hairlines fade, not alias
            round_ = np.sqrt(np.clip(1 - (dist / np.maximum(r + 0.5, 1.0)) ** 2, 0, 1))
            h = cover * (0.35 + 0.65 * round_) * (0.45 + 0.55 * np.sqrt(r / (self.width * H)))
            box = (slice(y0, y1), slice(x0, x1))
            on = h > height[box]
            height[box] = np.where(on, h, height[box])
            t = (tr["time"][p] + (tr["time"][i] - tr["time"][p]) * s) / last
            closer = dist < near2[box]
            when[box] = np.where(on | (closer & (height[box] <= 0)), t, when[box])
            near2[box] = np.where(closer, dist, near2[box])
            seed[box] = np.where(closer[..., None], np.stack([xx, yy], -1), seed[box])
        dist, when = _spread(seed, when)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        inside = np.clip(self._inside((xs + 0.5) / H - W / H / 2, (ys + 0.5) / H - 0.5) * H, 0, 1)
        cell = H / self.cells
        tissue = 0.15 + 0.85 * (1 - np.exp(-(dist / (1.3 * cell)) ** 2))
        self._array = np.stack([np.clip(height, 0, 1) * inside, np.clip(when, 0, 1), tissue * inside, np.ones_like(height)], -1).astype(np.float32)
        return self._array

    def render(self) -> np.ndarray:
        """uint8 RGBA, row 0 = top."""
        return (np.clip(self.array()[::-1], 0, 1) * 255 + 0.5).astype(np.uint8)


def _spread(seed, when):
    """Jump flooding: distance to the nearest vein, and the arrival time carried out from it."""
    H, W = when.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    best = np.hypot(seed[..., 0] - xs, seed[..., 1] - ys)
    step = 1 << max(int(math.ceil(math.log2(max(H, W)))) - 1, 0)
    while step >= 1:
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if not (dx or dy) or abs(dy) >= H or abs(dx) >= W:
                    continue
                to = (slice(max(0, -dy), min(H, H - dy)), slice(max(0, -dx), min(W, W - dx)))
                fro = (slice(max(0, dy), min(H, H + dy)), slice(max(0, dx), min(W, W + dx)))
                s = seed[fro]
                d = np.hypot(s[..., 0] - xs[to], s[..., 1] - ys[to])
                on = d < best[to]
                if on.any():
                    best[to] = np.where(on, d, best[to])
                    when[to] = np.where(on, when[fro], when[to])
                    seed[to] = np.where(on[..., None], s, seed[to])
        step //= 2
    return best, when
