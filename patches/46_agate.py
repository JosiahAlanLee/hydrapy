"""Polished agate under a moving lamp. The stone is a picture that light falls on; its height field catches the edges.

o0  two lamps just above the stone    o1  the agate    o2  its height, with a slight unevenness of polish
o3  the lit slab
"""
from hydrapy import *


def lamp(size, x, y, r, g, b):
    return shape(48, size, 0.01).scale(1, 9 / 16).scroll(x, y).color(r, g, b)


(lamp(.030, Lfo(.06, lo=-.40, hi=.40), Lfo(.083, lo=-.30, hi=.32), 1, .80, .55)
 + lamp(.022, Lfo(.047, lo=-.42, hi=.42, phase=.5), Lfo(.059, lo=-.34, hi=.30, phase=.3), .45, .65, 1)).out(o0)
stone = agate(1.15, 8, .40, Lfo(.02, lo=.25, hi=1), .015, seed=4)
stone.out(o1)
stone.a().add(stone.luma(0, 1).saturate(0), .10).out(o2)
src(Radiance(light=o0, ground=o1, relief=o2, size=(320, 180), bounces=2, haze=.5, power=9, air=0, sky=(.05, .06, .09),
             sky_low=(.03, .02, .02), depth=.07, shine=.9, gloss=60, exposure=1.7)).out(o3)
render(o3)
