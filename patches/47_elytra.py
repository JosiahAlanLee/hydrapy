"""Beetle wing cases: scales on a triangular lattice, coloured by diffraction rather than pigment.

o0  a lamp circling over the shell    o1  the scales' surface normals
o2  the same shell with its ridges in disorder: mother of pearl
o3  the shell in the lamp's light
"""
from hydrapy import *

turn = Time() * .25
(shape(48, .05, .01).scale(1, 9 / 16).scroll(Lfo(.07, lo=-.38, hi=.38), Lfo(.09, lo=-.36, hi=.36)).color(1, .9, .75)).out(o0)
scales = cells(6, .05, 1, .3).modulate(noise(1.1, .03), .06)
scales.r().add(fbm(.9, 2, .03).r(), 2.2).bake().normalMap(.020, 2).out(o1)
seam = scales.b().thresh(.06, .06)
field = Radiance(light=o0, size=(256, 144), bounces=2, haze=.8, power=14, sky=(.30, .36, .50), sky_low=(.30, .18, .24), view="field")


def shell(pitch, disorder, gain):
    """Two lights on opposite sides, so no flank of a scale is ever quite dark."""
    n = src(o1)
    return n.iridesce(pitch, disorder, turn, .80, .4, .16, gain).add(n.iridesce(pitch, disorder, turn + 2.4, .62, .4, .16, gain), .8)


shell(1.1, .95, .55).mult(seam).out(o2)
shell(.58, .04, .75).add(solid(.03, .06, .05)).mult(src(field)).mult(seam).gamma(1.7).out(o3)
render(o3)
