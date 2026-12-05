# NCA export to uzdoom-nullrun

`hydrapy.nca.export_simtexture_glsl(model, rate=0.5, seed=0)` returns a
`{"step": source, "display": source}` dictionary for a **four-channel**
`NCAModel`. Write the sources into a PK3, alongside a base texture and GLDEFS:

```python
from pathlib import Path
from hydrapy.nca import NCAModel, export_simtexture_glsl
shaders = export_simtexture_glsl(NCAModel.load("fungal.npz"))
for kind, source in shaders.items():
    Path(f"{kind}.frag").write_text(source)
```

```
simulationtexture FUNGAL {
    stepshader "shaders/step.frag"
    displayshader "shaders/display.frag"
    resolution 128
    updaterate 15
}
```

The merged fork's OpenGL ABI uses `previousState`, `initializing`, `time`,
`dt`, `seedCount`, `seeds[32]`, and `seedChannels[32]`. The display sampler is
`state`. Initialization writes zero; each subsequent engine update runs one
NCA step. RGB is `clamp(state.rgb + 0.5, 0, 1)` with opaque alpha. Perception
uses circular boundaries and the same filter order as HydraPy. Vulkan is not
supported by this fork primitive.

`SimTexture.Seed("FUNGAL", u, v, radius, channel, amount)` queues a circular,
periodic brush after the NCA update. Negative amounts clear **all channels**
inside the disc; nonnegative amounts add to the selected channel (0–3).
These are explicit exporter semantics, not the engine's built-in brush math.
Paint and perturbation textures are not exported. Models with more channels
are rejected rather than silently truncated.

Use `rate=1` for deterministic numeric comparisons; floating-point hashes at
fractional rates can choose different update cells on CPU and GPU. Full updates
from a spatially uniform zero state remain uniform: use seed discs to break
symmetry, or use the usual fractional update rate for texture growth.

No extra delta clamp or supposed temporal luminance limiter is inserted:
either would alter the trained rule, and a stateless display shader cannot
compare against the previous displayed frame. Check a capture of each actual
trained model for flashing, bounded state, and its long-term appearance before
using it in a player build. Passing shader tests alone establishes none of
those properties. The exporter requires no C++ changes.
