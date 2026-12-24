"""Textures drawn by several shader passes: one plan, run by the desktop GL backend and by the HTML page.

A ``PassTexture`` describes its GPU work as data. ``plan()`` returns::

    targets   name -> {"w", "h", "n": colour attachments (1-3), "linear": bool} or {"frame": True, "n": 1}
    tables    name -> {"w", "h", "data"}: constant float textures. data is a flat list (one value per texel)
              or a float32 array (h, w, 4)
    programs  name -> GLSL ES 3.00 fragment source, without the #version line
    passes    [{"prog", "out", "ints": {uniform: int}, "tex": {sampler: "target:attachment" | "#table" | "@input"}}]

Passes run in order, each covering its target (or the ``vp`` = (w, h) corner of it). The texture's value is
the target called ``view``. ``inputs`` maps a name to an output (or None), ``params`` maps a name to a signal;
every parameter is a float uniform of the same name, sent to whichever programs declare it, as are ``time``,
``resolution`` (the target's size) and ``frame`` (the whole picture's).

The passes run just before the first output that samples the texture is drawn, once per frame. An input on
a lower-numbered output is therefore this frame's picture; one on a higher-numbered output is the last frame's.
"""
from __future__ import annotations

import base64
import math
from typing import Optional

import numpy as np

from .core import Output, Texture

ES_HEADER = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"
DESKTOP_HEADER = "#version 330 core\n"


class PassTexture(Texture):
    inputs: dict
    params: dict

    def plan(self) -> dict:
        raise NotImplementedError

    def values(self, ctx) -> dict:
        out = {}
        for k, s in self.params.items():
            v = float(s(ctx))
            out[k] = v if math.isfinite(v) else 0.0
        return out

    # -- HTML export ------------------------------------------------------------
    def pass_spec(self) -> dict:
        p = self.plan()
        tables = {k: t if isinstance(t["data"], list) else
                  {"w": t["w"], "h": t["h"], "rgba": base64.b64encode(np.asarray(t["data"], "<f4").tobytes()).decode("ascii")}
                  for k, t in p["tables"].items()}
        return {"name": self.name, "targets": p["targets"], "tables": tables,
                "programs": {k: ES_HEADER + v for k, v in p["programs"].items()}, "passes": p["passes"],
                "inputs": {k: (o.name if o is not None else None) for k, o in self.inputs.items()},
                "params": {k: s.js() for k, s in self.params.items()}}

    # -- desktop GL ---------------------------------------------------------------
    def _gl_resources(self, r):
        res = getattr(self, "_gl", None)
        if res is not None and res["renderer"] is r:
            return res
        from array import array

        from .glsl import VERTEX_DESKTOP
        ctx, plan = r.ctx, self.plan()
        near, linear = r.gl.NEAREST, r.gl.LINEAR
        res = {"renderer": r, "plan": plan, "targets": {}, "tables": {}, "programs": {}, "frame": None}
        for name, t in plan["targets"].items():
            size = tuple(r.size) if t.get("frame") else (t["w"], t["h"])
            texs = []
            for _ in range(t["n"]):
                tex = ctx.texture(size, 4, dtype="f2")
                f = linear if t.get("linear") or t.get("frame") else near
                tex.filter = (f, f)
                tex.repeat_x = tex.repeat_y = bool(t.get("frame"))
                texs.append(tex)
            fbo = ctx.framebuffer(color_attachments=texs)
            fbo.use()
            ctx.clear(0.0, 0.0, 0.0, 0.0)
            res["targets"][name] = {"tex": texs, "fbo": fbo, "size": size}
        for name, t in plan["tables"].items():
            flat = isinstance(t["data"], list)
            data = array("f", t["data"]).tobytes() if flat else np.ascontiguousarray(t["data"], np.float32).tobytes()
            tex = ctx.texture((t["w"], t["h"]), 1 if flat else 4, data=data, dtype="f4")
            tex.filter = (near, near)
            res["tables"][name] = tex
        for name, src in plan["programs"].items():
            try:
                p = ctx.program(vertex_shader=VERTEX_DESKTOP, fragment_shader=DESKTOP_HEADER + src)
            except Exception as e:
                raise RuntimeError(f"{type(self).__name__} shader {name!r} did not compile: {e}")
            res["programs"][name] = (p, ctx.vertex_array(p, [(r.vbo, "2f", "position")]))
        self._gl = res
        return res

    def gl_solve(self, r, ctx):
        """Run the passes for this frame (called by the renderer before an output that samples this texture)."""
        res = self._gl_resources(r)
        if res["frame"] == r.frame:
            return
        res["frame"] = r.frame
        values = self.values(ctx)
        values["time"] = float(ctx.time)
        for ps in res["plan"]["passes"]:
            prog, vao = res["programs"][ps["prog"]]
            t = res["targets"][ps["out"]]
            t["fbo"].use()
            r.ctx.viewport = (0, 0, *(ps.get("vp") or t["size"]))
            for i, (sampler, ref) in enumerate(ps["tex"].items()):
                if ref[0] == "@":
                    out: Optional[Output] = self.inputs.get(ref[1:])
                    tex = r.outs[out.name]["ring"][0]["tex"] if out is not None else r._blank
                elif ref[0] == "#":
                    tex = res["tables"][ref[1:]]
                else:
                    name, k = ref.split(":")
                    tex = res["targets"][name]["tex"][int(k)]
                tex.use(location=i)
                r._set(prog, sampler, i)
            for k, v in ps["ints"].items():
                r._set(prog, k, int(v))
            for k, v in values.items():
                r._set(prog, k, v)
            r._set(prog, "resolution", (float(t["size"][0]), float(t["size"][1])))
            r._set(prog, "frame", (float(r.size[0]), float(r.size[1])))
            vao.render(r.gl.TRIANGLES)

    def gl_texture(self, r):
        return self._gl_resources(r)["targets"]["view"]["tex"][0]

    def gl_release(self, r):
        res = getattr(self, "_gl", None)
        if res is None or res["renderer"] is not r:
            return
        for t in res["targets"].values():
            t["fbo"].release()
            for tex in t["tex"]:
                tex.release()
        for tex in res["tables"].values():
            tex.release()
        for p, vao in res["programs"].values():
            vao.release()
            p.release()
        self._gl = None
