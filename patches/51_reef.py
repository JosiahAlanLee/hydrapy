"""A reef: six colonies grow, the water warms, the colour goes out of them, and some of it comes back.

Bleaching passes from polyp to polyp, algae settles on what stays white too long, and once it is cool, living coral takes
back its neighbours. Try ``weather={"heat": [(0, 0), (25, 0), (29, .5), (34, .5), (38, 0)]}``: the same reef, spared.

o0  the living tips glow    o1  the coral    o2  its height    o3  the reef in moving light, warmer as the water warms
"""
from hydrapy import *

reef = Colony("coral", seed=2)
heat = reef.weather("heat")
src(reef.glow).out(o0)
sand = gradient().g().invert().thresh(.955, .02).mult(fbm(30, 4, 0).color(.80, .70, .52).add(solid(.12, .10, .07)))
sand.mult(src(reef).a().thresh(.012, .008).invert()).add(src(reef)).out(o1)
src(reef).a().add(fbm(12, 3, 0), .06).out(o2)

ripple = Lfo(.23, lo=-.10, hi=.10) + Lfo(.37, lo=-.05, hi=.05)
src(Radiance(light=o0, solid=o1, relief=o2, size=(384, 216), bounces=3, density=11, scatter=.98, haze=.9, power=1.2, air=.10,
             sky=(.62, .86, .95), sky_low=(.30, .34, .46), sky_power=1 - heat * .15,
             sun=(1, .96, .84), sun_angle=1.9 + ripple, sun_power=.75 + heat * .25, sun_size=.06,
             depth=.045, shine=.30, gloss=22, exposure=2.0)) \
    .add(gradient().g().color(.00, .12, .24)).color(1 + heat * .22, 1, 1 - heat * .22).out(o3)
render(o3)
if __name__ == "__main__":
    print(reef.story())
