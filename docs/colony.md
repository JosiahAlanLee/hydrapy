# Colonies: cells that decide

[Documentation](README.md) · [Project home](../README.md) · [Preview film](living_preview.mp4)

| | |
| --- | --- |
| ![Frogspawn, some hatched, some mouldy](assets/living_frogspawn.jpg) [`49_frogspawn`](../patches/49_frogspawn.py) | ![Leaf skin in a drought](assets/living_epidermis.jpg) [`50_epidermis`](../patches/50_epidermis.py) |
| ![A reef before the heat](assets/living_reef.jpg) [`51_reef`](../patches/51_reef.py) | ![Tissue beside the tree of its questions](assets/living_garden_of_forking.jpg) [`52_garden_of_forking`](../patches/52_garden_of_forking.py) |

```python
skin = Colony("plant", seed=2)
src(skin).out(o1)                 # the cells: rgb = colour, alpha = height
src(skin.glow).out(o0)            # a flash wherever something happens
print(skin.story())
```

```
  3.2 s  divide, 147 times until 18.7 s
 18.8 s  stoma, 43 times until 42.4 s
 30.4 s  dead, 25 times until 39.5 s
 33.0 s  drought at its height (1)
 48.0 s  the end: 86 cell, 39 stoma, 25 dead
```

## Rules

About twice a second every cell walks down a tree of questions and does what it finds at the end. Nothing else directs it.

```python
rules = ask("drought > .55",
            ask("chance < .01", "die", "rest"),
            ask("size < 1", "grow",
                ask("near stoma > 0", "divide",
                    ask("chance < .1", "become stoma", "divide"))))
Colony("plant", rules=rules)
```

A question is `"sense > number"`, `"sense < number"` or `"is kind"`; an answer is an action or another `ask`.

| Senses | |
| --- | --- |
| `chance` | A new random number, 0..1, each time it is asked |
| `age`, `size`, `stage`, `generation` | Seconds alive; 1 = full grown; development 0..1; divisions since the first cell |
| `crowd`, `near <kind>` | Cells touching; touching cells of one kind |
| `light`, `height`, `room` | 1 = nothing overhead; 0 bottom .. 1 top; share of the colony's cells not used yet |
| any `weather` name | The same for every cell: `weather={"heat": [(0, 0), (25, 0), (29, 1)]}`, as (second, value) |

| World | Kinds | Actions made for it |
| --- | --- | --- |
| `"plant"` | `cell`, `stoma`, `dead` | `divide` (the nucleus parts, a plate forms, the halves separate), `grow`, `die` |
| `"spawn"` | `egg`, `spoiled`, `tadpole`, `husk` | `develop` (cleavage, groove, tail), `hatch` |
| `"coral"` | `polyp`, `tip`, `bleached`, `algae` | `extend`, `fork`, `bud`, `recover` |

`rest` and `become <kind>` work everywhere. A misspelt question or action is refused with a list of the ones that exist.

## Telling a story with it

**Change the weather.** The same reef, the same seed, half the heat: nothing bleaches.

```python
Colony("coral", seed=2, weather={"heat": [(0, 0), (25, 0), (29, .5), (34, .5), (38, 0)]})
```

**Change one rule.** With mould this catching, about 32 of the 54 eggs are lost, against 13 with the usual rules (averages over five seeds).

```python
Colony("spawn", seed=4, rules=
    ask("is tadpole", "rest",
        ask("is spoiled", "rest",
            ask("near spoiled > 0",
                ask("chance < .02", "become spoiled", "develop"),
                ask("stage > .98", "hatch",
                    ask("chance < .001", "become spoiled", "develop"))))))
```

**Change the teller.** The life is worked out once and kept, so `clock` can be anything, and any moment can be drawn on its own:

```python
Colony("spawn", clock=Lfo(1/60, "tri", lo=0, hi=48))      # hatch, then un-hatch
Colony("spawn", clock=cv.cv[0] * 4.8)                     # a knob or an envelope moves through time
```

**Let events play something.** Everything that happens is also a signal.

```python
reef.event("bleached")            # jumps up at each event and dies away; decay=0.35 seconds
reef.count("polyp")               # share of the colony, 0..1
reef.weather("heat")
reef.when("algae")                # the story second it first happened, or None
reef.events                       # [(second, what, cell), ...]
cv = CvOut(device="ES-3", channels=[0, 1])                # out to the modular
cv.send(0, reef.event("fork") * 5).send(1, reef.count("bleached") * 5)
```

## The rules, drawn as a plant

```python
tree = Decisions(reef)
src(tree).layer(src(tree.labels)).out(o1)
src(tree.glow).out(o0)
```

The trunk is the first question, each fork an answer, each bud an action. Light runs up the branches cells are taking at that moment, warm for yes
and cool for no. A branch starts as a hair and thickens with use by the same r³ law as a [vein](lighting.md#venation-things-that-branch), so at the end the
plant's shape is a record of what the colony did.

## What is and isn't biology

Taken from life: plant cells divide across their middle after the nucleus parts, and each new wall roughly crosses the last; pores keep at least one
cell between them; in a drought pores close and the living part shrinks from the wall; frog eggs cleave 2, 4, 8 .. and float dark side up;
bleached coral can regain its colour or be overgrown.

Invented: every number. Rates are chosen so a story fits in a minute, cells are discs pressed together rather than measured shapes, and water,
sugar and genes don't exist here.

## Cost

Working out a life takes from under a second (frogspawn) to a few seconds (460 polyps), once, when it is first drawn. After that each picture is two shader passes.
An HTML page stores the whole life: 1.5-5 MB for the patches here.
