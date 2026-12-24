"""A clutch of frogspawn, from laying to the last swimmer. The story is worked out from the rules; nothing is keyframed.

Each egg cleaves (1, 2, 4 .. 64 cells), folds a groove, grows a tail and hatches when it is ready. A few go
mouldy, and mould can pass to an egg that touches one. Change ``seed`` for another clutch, ``warmth`` for another spring.

o0  a glint at each hatching    o1  the clutch    o2  its height    o3  the pond, with the sun crossing over it
"""
from hydrapy import *

pond = Colony("spawn", seed=2)
src(pond.glow).mult(solid(.55, .55, .55)).out(o0)
murk = fbm(3, 5, .03).color(.030, .050, .040).add(fbm(14, 3, 0).color(.02, .025, .015))
murk.layer(src(pond).color(1, 1, 1).luma(.02, .02)).out(o1)
src(pond).a().add(fbm(2.5, 3, .10), .10).out(o2)

day = pond.weather("warmth")
src(Radiance(light=o0, solid=o1, relief=o2, size=(384, 216), bounces=4, density=16, scatter=.97, haze=.5, power=3, air=.03,
             sky=(.30, .42, .50), sky_low=(.10, .14, .12), sky_power=.55 + day * .35,
             sun=(1, .84, .58), sun_angle=Lfo(1 / 96, lo=.6, hi=2.5), sun_power=day * .8, sun_size=.10,
             depth=.075, shine=.55, gloss=34, exposure=2.1)).out(o3)
render(o3)
if __name__ == "__main__":
    print(pond.story())
