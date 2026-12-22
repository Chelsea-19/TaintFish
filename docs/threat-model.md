# Threat Model & Limitations

## Guarantees
1. **Fail-Closed Mutating Tools**: `L2`/`L3` tools without a `policy_check` are rejected at registration (`validate_and_freeze_tools`) or blocked by `TaintFishGuard`.
2. **Argument Freezing & Schema Validation**: Arguments are deep-copied before `policy_check` and validated for required keys, non-blank sensitive parameters, and strict JSON types.
3. **Minimized Channel-1 Intent Gate**: `build_intent_gate_payload()` replaces raw external URLs/queries with opaque handles (`doc_1`, ...) and redacts tainted free-text bodies.

## Explicit Limitations
- **Pattern-Based Entity Extraction**: `ProvenanceTracker` uses regexes (`iban`, `email`, `url`); it does not guarantee tracking across arbitrary encodings, obfuscation, or semantic paraphrasing.
- **In-Memory State Store**: `AuthoritativeStateStore` is single-process in-memory; production deployments require persistent, concurrency-safe storage and authenticated reviewer identities.
- **Model-Assisted Gates**: `taintfish_commit_gate` and `run_goldfish_review` rely on LLM judgment for semantic intent/injection checks and are not formal proofs of immunity to all prompt injections.
