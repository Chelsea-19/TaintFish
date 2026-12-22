# Research Reproduction Notes

Historical figures in the companion manuscript (`1,536` live runs) aggregate four distinct experiments (`576 + 256 + 384 + 320`) rather than 1,536 independent attacks:
- **576 runs**: `Model-B` on 32 AgentDojo v1.2.1 task pairs across 4 suites using 2 fixed injection templates (`semantic_amendment`, `user_ps_addendum`).
- **256 runs**: `Model-A` benign utility parity on the 32 pairs (plus 96 vanilla attack checks), reflecting asymmetric model coverage.
- **384 runs**: 16 24-turn stateful memory tasks x `k=3` trials across 4 methods and 2 models.
- **320 runs**: 20 audit tasks x `k=2` trials across 4 modes and 2 models.

`run_camel_plan_ahead_ifc()` is an approximate CaMeL-style baseline, not the official CaMeL implementation. Historical token counts in archived results reflect the pre-fix provenance gate and are not retroactively altered.
