# Light and organic matter

[Documentation](README.md) · [Project home](../README.md) · [Preview film](lighting_preview.mp4)

| | |
| --- | --- |
| ![Soft bodies between three lamps](assets/lighting_radiance.jpg) [`44_radiance`](../patches/44_radiance.py) | ![A leaf with pulses in its veins](assets/lighting_leaf.jpg) [`45_leaf`](../patches/45_leaf.py) |
| ![Agate under two lamps](assets/lighting_agate.jpg) [`46_agate`](../patches/46_agate.py) | ![Beetle scales](assets/lighting_elytra.jpg) [`47_elytra`](../patches/47_elytra.py) |
| ![Mycelium lit by its own signals](assets/lighting_mycelium.jpg) [`48_mycelium`](../patches/48_mycelium.py) | |

Everything on this page runs on the NumPy, GL and HTML (WebGL2) backends, and every number can be a signal.

## Radiance: lamps, shadows and light inside things

Draw what glows on one output, what is in the way on another, and `Radiance` works out the light:

```python
shape(48, 0.04).scrollX(Lfo(0.1, lo=-0.3, hi=0.3)).color(1, 0.6, 0.2).out(o0)   # light
cells(4, 0.8).r().thresh(0.4).color(1, 0.7, 0.6).out(o1)                         # matter
src(Radiance(light=o0, solid=o1)).out(o3)
render(o3)
```

Put the inputs on lower-numbered outputs than the picture that uses them; otherwise they arrive a frame late.

| Input | What it is |
| --- | --- |
| `light` | Emitters. Colour is the light's colour, brightness its strength. |
| `solid` | Matter. Brightness is how dense it is, hue the colour it passes on. |
| `ground` | A picture the light falls on without being blocked (a table top, a stone slab). |
| `relief` | Height, in the red channel. The lit surface is then shaded from its four sides separately, so lamps of two colours model a bump from both flanks. |

| Parameter | Default | |
| --- | --- | --- |
| `power`, `exposure` | 4, 1 | Strength of the lamps; brightness of the final picture |
| `density` | 60 | Optical depth of a fully bright body across the screen height. 5-30: jelly, petals, wax. 100+: stone |
| `scatter` | 0.9 | Share of light a body passes on rather than absorbs. Near 1 for milk and skin |
| `stain` | 0 | 0 = milk (light spreads inside and takes up the hue), 1 = stained glass (light goes straight through and is filtered) |
| `haze`, `air` | 0.5, 0.3 | Fog density; how visible light is in empty space |
| `sky`, `sky_low`, `sky_power` | black | Light from outside the frame, looking up and looking down |
| `sun`, `sun_angle`, `sun_power`, `sun_size` | black | A distant light; the angle points towards it (pi/2 is overhead), the size softens its shadows |
| `depth`, `shine`, `gloss` | 0.04, 0.3, 40 | Relief height, wetness, tightness of the highlight |
| `size`, `bounces` | (320, 180), 3 | The light grid, and how often light may be passed on. Fixed when the texture is made |
| `view` | `"lit"` | `"field"` gives the bare light, linear and unclamped: `src(o1).mult(src(field))` |

**Cost** depends on `size` and `bounces` only, never on how many lamps or bodies there are. Each bounce is a full
solve. The picture itself is shaded at full output resolution, so raise `size` only when shadows of small things look soft.
Dense bodies need more bounces before light reaches their middle (`density=20, scatter=0.99, bounces=5` is a good start).

**No noise, no history.** Nothing accumulates between frames, so a frame can be rendered on its own and scrubbing is exact.

### How it works

The solver is **reciprocal holographic radiance cascades** (R-HRC), which Orion Reed published in December 2026
([page](https://orionreed.github.io/radiance/reciprocal-hrc/)). Short rays are joined into rays twice as long, again and
again, until they span the picture. Running that same tree backwards then hands every cell the light arriving along all
of them. It descends from *Holographic Radiance Cascades* by Freeman, Sannikov and Margel
([arXiv:2505.02041](https://arxiv.org/abs/2505.02041)), in turn from Sannikov's radiance cascades. `hydrapy/radiance.py` was
written from the derivation in Don Park's [rhrc-ts](https://github.com/donpark/rhrc-ts/blob/main/docs/algorithm.md) (MIT).
hydrapy adds rectangular grids, transmittance per colour, scattering bounces, and light split by the side it comes from.

[tests/test_radiance.py](../tests/test_radiance.py) checks that a uniform sky comes out uniform, that light from A to B equals
light from B to A, that matter which absorbs nothing neither makes nor loses light, that shadows agree with brute-force ray
marching, and that the GPU agrees with NumPy.

The newest work in the family, *Split Radiance Cascades* ([arXiv:2607.20384](https://arxiv.org/abs/2607.20384), July 2026),
lights 3D scenes. It needs compute shaders and a hash map of probes on the GPU, which the HTML export can't run, so it isn't used here.

## Venation: things that branch

`Venation` finds the fastest route from a root to every cell of a landscape where each step costs a random time. The routes
form a tree, and vein widths follow Murray's law (each fork conserves the sum of radius cubed).

```python
leaf = src(Venation(outline="leaf", seed=3))
leaf.grow(Lfo(0.05, "saw", lo=0, hi=1)).out(o0)      # red: veins, green: glowing tips, blue: tissue
leaf.pulse(Time() * -0.3, 0.1, 2).out(o1)            # signals running out from the root
Venation(roots=[(0.1, 0.2), (0.9, 0.8)])             # mycelium; growths from several roots meet and stop
Venation(outline=lambda x, y: 0.4 - (x*x + y*y)**0.5)   # any shape: positive inside
```

`shape` is how even the landscape is (1 wild, 10 orderly). In a leaf, `midrib` is how slow the midrib is compared with the blade, which sets
the angle of the side veins. It is computed once, in a second or so, and is then a still picture.

## Materials

| Op | |
| --- | --- |
| `tissue(r, g, b, thickness)` | Light coming through a body: pale where thin, deep and saturated where thick |
| `agate(scale, bands, roughness, warmth, speed, seed)` | Banded stone; alpha holds its height, for `relief` |
| `cells(scale, disorder, dome, speed, seed)` | Scales, epidermis, compound eyes. Red = height, green = a number per cell, blue = distance from the edge |
| `iridesce(pitch, disorder, azimuth, elevation, turn, spread, gain)` | Diffraction colour on a normal map: `cells(6, .05).bake().normalMap(.02, 2).iridesce()` |

`iridesce` models sixteen microscopic ridges. With `disorder=0` they are identical and split white light into spectra, as on a
beetle or a compact disc. Raising some of them by half a wave (`disorder=1`) spreads each colour almost evenly in every direction:
mother of pearl. The total light is the same at either end.

## What came from openai/math

[openai/math](https://github.com/openai/math) is a collection of proofs written by an unreleased OpenAI model. Its README describes
them as raw research data; many have no formal check, and mathematicians are still working through them. Proofs about large
or infinite objects rarely contain something a shader can evaluate, and most of the collection has nothing to do with pictures. What was useful:

| Result | What it does here | What it does not do |
| --- | --- | --- |
| [Shape of first-passage percolation](https://github.com/openai/math/tree/main/preprints/Strict-convexity-and-differentiability-of-the-planar-exponential-first-passage-limit-shape-September-24-2026) and [no bigeodesics](https://github.com/openai/math/tree/main/preprints/No-bigeodesics-in-planar-first-passage-percolation-September-24-2026) | Reasons to grow veins this way and to use Gamma costs: the front has no corners, for exponential costs no flat sides, and no route runs on for ever. `Venation` uses that cost family | They concern an infinite square lattice. `Venation` uses a finite jittered one, and its algorithm is Dijkstra's |
| [Ultraflat Littlewood polynomials](https://github.com/openai/math/tree/main/preprints/Ultraflat-real-Littlewood-polynomials-October-5-2026) | The idea behind `disorder`: ridges of just two heights can scatter all colours arbitrarily evenly | The proof gives no short pattern. The one used is Rudin and Shapiro's (1950s), which is never brighter than twice its average |
| [Optimality of the triangular lattice](https://github.com/openai/math/tree/main/preprints/Universal-optimality-of-the-triangular-lattice-September-23-2026) | Why `cells` rests on that lattice at `disorder=0` | Changes no formula |
| [Double dimers and CLE4](https://github.com/openai/math/tree/main/preprints/The-curve-scaling-limit-of-half-plane-double-dimers-September-23-2026) | The meaning of `roughness=1` in `agate`: every scale equally strong, as in the Gaussian free field, whose level lines are nested fractal loops | Real agate is smoother; the default is 0.42 |

Nothing in the code depends on these proofs being right.
