"""Radiance: lamps drifting among soft bodies. Every shadow, glow and colour bleed is computed, none is painted.

o0  the lamps: whatever is drawn here is a light, in its own colour
o1  the bodies: brightness is density, hue is the colour they scatter
o2  their height, so the lamps also model them from the side
o3  the lit picture, with a low sun coming in from outside the frame
"""
from hydrapy import *


def lamp(size, x, y, r, g, b):
    return shape(48, size, 0.01).scale(1, 9 / 16).scroll(x, y).color(r, g, b)


(lamp(.050, Lfo(.05, lo=-.36, hi=.30), Lfo(.071, lo=-.30, hi=.25), 1, .50, .16)
 + lamp(.036, Lfo(.063, lo=-.20, hi=.40, phase=.4), Lfo(.043, lo=-.32, hi=.34, phase=.2), .22, .50, 1)
 + lamp(.030, Lfo(.037, lo=-.42, hi=.10, phase=.7), Lfo(.081, lo=-.10, hi=.36, phase=.5), 1, .20, .45)).out(o0)

flesh = cells(3.6, .8, 1, .12, seed=4).modulate(noise(2.2, .05), .035)
hue = solid(1, .66, .56).blend(solid(1, .90, .74), flesh.g()).blend(solid(.52, .84, .82), flesh.g().thresh(.68, .05))
flesh.r().thresh(.42, .06).mult(hue).out(o1)
flesh.r().out(o2)

src(Radiance(light=o0, solid=o1, relief=o2, size=(384, 216), bounces=5, density=20, scatter=.99, haze=.8, power=10,
             air=.26, sky=(.008, .014, .030), sky_low=(.02, .008, .014), sun=(1, .60, .32), sun_angle=2.6,
             sun_power=.12, sun_size=.05, depth=.11, shine=.35, gloss=30, exposure=1.4)).out(o3)
render(o3)
