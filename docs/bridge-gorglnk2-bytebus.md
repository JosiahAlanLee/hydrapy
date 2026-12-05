# Live Cross-App Bridge (`GORGLNK2` & `ByteBus LAN v1`)

`hydrapy.bridge` connects live telemetry from **Leviathan** or **Gorgon (VCV Rack)**
directly into HydraPy patches and `hydrapy.simtexture` CRT TV uniforms using the
pure Python standard library (zero external network dependencies).

## Protocols Implemented

| Protocol | Wire spec | Transport | State Lease | HydraPy Class |
| :--- | :--- | :--- | :---: | :--- |
| **SoundLink UDP v1 (`GORGLNK2`)** | `Gorgon/spec/soundlink-udp-v1.md` | 336 B loopback UDP (`127.0.0.1:9477`) | **750 ms** | `SoundLinkIn` |
| **ByteBus LAN v1 (`BBL1`/`BBQ1`/`BBC1`)** | `Gorgon/spec/bytebus-lan.md` | 40 B private/loopback IPv4 UDP @ 25 Hz | **750 ms** | `ByteBusLanIn` |

### Strict Contract Guarantees
- **`GORGLNK2`**: Enforces exact 336-byte length, ASCII `GORGLNK2`, `version=1`,
  `size=336`, zero reserved padding, finite nonnegative `beat`, `machine ∈ -1..191`,
  `mask ≤ 255`, exact positive-zero bits on masked-off controls (rejecting `-0.0`),
  modular 64-bit forward sequence deltas (`1..2^63-1`), baseline re-arm without
  synthetic rising edges, inactive stopped snapshots (`playing=0`), and 750 ms
  local monotonic lease expiry.
- **`ByteBus LAN v1`**: Enforces exact 40-byte `BBL1` framing, private/loopback/link-local
  IPv4 endpoints, per-session monotonicity (`seq`, `publications`, `micros`),
  retired-session rejection (64-entry history), and 750 ms lease expiry returning
  `None` (absent, never coerced to `0`). Supports `BBQ1` health probes and `BBC1`
  64-byte health telemetry replies.

## Quick Start: Driving a Live HydraPy Patch

```python
from hydrapy import Env, osc
from hydrapy.bridge import ByteBusLanIn, SoundLinkIn

sl = SoundLinkIn(port=9477)                 # matches Leviathan SoundLink Snapshot v1
bb = ByteBusLanIn("127.0.0.1:9488", rx_stream=1)

osc(sl.pitch(0).map(-2, 2, 6, 42), 0.1, bb.word * 2.0) \
    .scale(1.0 + 0.35 * Env(sl.trig(0), 0.02, 0.4)) \
    .out()
```

## Quick Start: Driving a Null Run `SimTexture` CRT Screen

```python
from hydrapy.bridge import ByteBusLanIn, SimTextureBridgeDriver, SoundLinkIn
from hydrapy.simtexture import CRTConfig, export_chladni_simtexture, render_simtexture_frames

sl = SoundLinkIn(port=9477)
bb = ByteBusLanIn("127.0.0.1:9488", rx_stream=1)
driver = SimTextureBridgeDriver(soundlink=sl, bytebus=bb)
bundle = export_chladni_simtexture("NRTV_CHLD", crt=CRTConfig(palette="amber"))

frames = render_simtexture_frames(bundle, frames=60, param_fn=driver.params, seed_fn=driver.seeds)
```
