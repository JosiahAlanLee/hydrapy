"""Logic as a plant. Left: tissue under a microscope. Right: the questions every one of those cells keeps asking.

Light runs up the branches that cells are taking at this moment, warm for yes and cool for no, and a branch thickens each
time it is used. The bough on the right stays a hair until the drought; then half the light in the tree goes that way.

o0  the light    o1  tissue and tree    o2  their height    o3  the lit picture, with the questions written in
"""
from hydrapy import *

skin = Colony("plant", seed=2)
tree = Decisions(skin, box=(.37, .03, .99, .90))
dry = skin.weather("drought")

lens = shape(96, .56, .004).scale(1, 9 / 16).scroll(.315, .02)
seen = lambda c: c.scale(.62).scroll(.315, .02).mult(lens)
rim = shape(96, .585, .004).scale(1, 9 / 16).scroll(.315, .02).sub(lens)
(seen(src(skin.glow)).mult(solid(.35, .35, .35)) + src(tree.glow).mult(solid(1.3, 1.3, 1.3))).out(o0)
(seen(src(skin)) + rim.color(.30, .25, .18) + src(tree)).out(o1)
(seen(src(skin).a()) + rim + src(tree).a()).out(o2)
src(Radiance(light=o0, ground=o1, relief=o2, size=(480, 270), bounces=2, haze=.7, power=3.5, air=.035,
             sky=(.50, .56, .52), sky_low=(.30, .32, .26), sky_power=1 - dry * .4, sun=(1, .70, .40), sun_angle=2.3,
             sun_power=.10 + dry * .55, sun_size=.2, depth=.030, shine=.25, gloss=24, exposure=1.35)) \
    .layer(src(tree.labels).color(.96, .92, .80)).out(o3)
render(o3)
if __name__ == "__main__":
    print(skin.story())
