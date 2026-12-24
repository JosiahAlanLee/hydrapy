"""A leaf growing with the light behind it.

o0  the light: the growing tips, then pulses running out along the veins
o1  the blade as a dense body (it shades itself and glows where light soaks in)
o2  the blade's height: veins stand up, the tissue between them swells
o3  the lit leaf; a sun moves slowly round it
"""
from hydrapy import *

leaf = src(Venation(outline="leaf", seed=3, cells=110, width=.013))
size = Lfo(1 / 40, "saw", lo=.02, hi=1.6)                       # grown after 25 s, then it stays a while
now = leaf.grow(size, .10)

(now.g().color(1, .75, .35) + leaf.pulse(Time() * -.35, .12, 2).mult(now.r()).color(.55, 1, .45).mult(solid(.5, .5, .5))).out(o0)

blade = now.b().tissue(.66, .92, .34, 1.5).mult(now.b().thresh(.07, .05))
blade.blend(solid(.93, .96, .62), now.r().thresh(.30, .15)).out(o1)
now.b().mult(solid(.45, .45, .45)).add(now.r(), .8).out(o2)

src(Radiance(light=o0, solid=o1, relief=o2, size=(384, 216), bounces=4, density=7, scatter=.96, haze=.35, power=5,
             air=.05, sky=(.10, .13, .16), sky_low=(.05, .035, .02), sun=(1, .86, .62),
             sun_angle=Lfo(1 / 50, lo=.5, hi=2.6), sun_power=.9, sun_size=.12, depth=.035, shine=.25, gloss=24,
             exposure=1.25)).out(o3)
render(o3)
