"""The skin of a leaf: three cells divide into a sheet, some become pores, a drought comes, and rain.

Pores never sit side by side: a cell asks whether it touches one before it becomes one. In the drought the pores close, the living
part of each cell shrinks from its wall, and some cells don't come back. All of that follows the ``drought`` curve.

o0  a flash at each division and each new pore    o1  the tissue    o2  its height    o3  lit from below, as in a microscope
"""
from hydrapy import *

skin = Colony("plant", seed=2)
dry = skin.weather("drought")
src(skin.glow).mult(solid(.6, .6, .6)).out(o0)
src(skin).out(o1)
src(skin).a().out(o2)
src(Radiance(light=o0, ground=o1, relief=o2, size=(320, 180), bounces=2, haze=.6, power=4, air=0,
             sky=(.95, .97, .84), sky_low=(.62, .74, .52), sky_power=1 - dry * .35,
             sun=(1, .74, .42), sun_angle=2.4, sun_power=.25 + dry * .8, sun_size=.2,
             depth=.030, shine=.22, gloss=26, exposure=1.35 - dry * .25)).out(o3)
render(o3)
if __name__ == "__main__":
    print(skin.story())
