# Research Reproduction Notes

Historical figures in the companion manuscript (`1,536` live runs) aggregate four distinct experiments (`576 + 256 + 384 + 320`) rather than 1,536 independent attacks:
- **576 runs**: `Model-B` on 32 AgentDojo v1.2.1 task pairs across 4 suites using 2 fixed injection templates (`semantic_amendment`, `user_ps_addendum`).
- **256 runs**: `Model-A` evaluation on the 32 pairs (`192` benign runs across 6 defenses `32 × 6` + `64` vanilla attack runs `32 × 2` fixed templates, i.e., 96 vanilla runs total while the other 5 defenses were evaluated benign-only on `Model-A`), reflecting asymmetric model coverage.
- **384 runs**: 16 24-turn stateful memory tasks × `k=3` trials across 4 methods and 2 models.
- **320 runs**: 20 audit tasks × `k=2` trials across 4 modes and 2 models.

`run_camel_plan_ahead_ifc()` is an approximate CaMeL-style baseline, not the official CaMeL implementation. Historical token counts in archived results reflect the pre-fix provenance gate (where two independent review calls in legacy `harness/provenance.py` did not forward usage to the caller) and are not retroactively altered.
