"""Mycelium: threads through dark soil, lit only by the signals running along them.

o0  the pulses (the only light)    o1  soil and stones, which cast shadows    o2  the threads' height    o3  the lit ground
"""
from hydrapy import *

net = src(Venation(roots=[(.12, .2), (.86, .8), (.62, .1)], cells=100, shape=1, width=.010, seed=11, finest=4))
beat = Time() * -.22
(net.pulse(beat, .16, 3).color(.35, 1, .62) + net.pulse(beat * .61, .05, 2).color(1, .55, .20)).out(o0)
grit = cells(5.5, 1, 1, 0, seed=9).modulate(noise(3, 0), .05)
stones = grit.r().mult(grit.g().thresh(.70, .02)).thresh(.45, .08)
stones.mult(solid(.55, .42, .36)).add(net.r().thresh(.2, .1).mult(solid(.9, .84, .7)), .25).out(o1)
fbm(9, 5, 0, .6).mult(solid(.35, .35, .35)).add(grit.r().mult(stones), .8).add(net.r(), .5).out(o2)
src(Radiance(light=o0, solid=o1, relief=o2, size=(480, 270), bounces=3, density=30, scatter=.95, haze=.7, power=3.2, air=.11,
             sky=(.006, .008, .016), depth=.05, shine=.5, gloss=22, exposure=1.7)).out(o3)
render(o3)
