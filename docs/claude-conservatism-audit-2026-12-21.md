# Claude conservatism audit: hydrapy

Date: 2026-12-21

## Scope

Pattern-based review of selected Claude-touched hyperbolic operators, session handling, tracker validation, and performance fallback behavior. This was not exhaustive. Recommendations only; no source files were changed.

## Findings

### Simplification candidate: make invalid-parameter behavior consistent

[hydrapy/ops_hyperbolic.py](https://github.com/JosiahAlanLee/hydrapy/blob/8ba46da74d50d085c7bdbb72741f84c680a8343c/hydrapy/ops_hyperbolic.py) raises for static invalid `p/q` values at lines 98-102 but returns the input unchanged for dynamic invalid values at lines 105-107 and in the GLSL path. Define one documented diagnostic policy for static and dynamic inputs. Retain the fold limits that keep evaluation bounded.

### Intentional safeguards to keep

- [hydrapy/session.py](https://github.com/JosiahAlanLee/hydrapy/blob/8ba46da74d50d085c7bdbb72741f84c680a8343c/hydrapy/session.py) intentionally drops and records late triggers, still applies late state changes including gate-off, and resets routes on exit. Those behaviors prevent stuck state and silent divergence.
- [hydrapy/tracker_v3.py](https://github.com/JosiahAlanLee/hydrapy/blob/8ba46da74d50d085c7bdbb72741f84c680a8343c/hydrapy/tracker_v3.py) strictly validates tracker scores. Keep that validation.
- Performance fallback telemetry described in [docs/PERFORMANCE.md](https://github.com/JosiahAlanLee/hydrapy/blob/8ba46da74d50d085c7bdbb72741f84c680a8343c/docs/PERFORMANCE.md) makes degraded behavior observable. Keep the telemetry rather than merely deleting the fallback.

## Verification

Documentation-only report. No Python, GLSL, audio, or other test suite was run, and no source file was changed.
