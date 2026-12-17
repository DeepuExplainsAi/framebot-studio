# Spec: CPU compositor allocation cost — V1

## Objective
On devices where `filmcraft.info().compositor == "cpu"`, scrubbing a heavy project spends most time in `Image::new` (zero-fill via `Vec::resize`) and `over_black_row`. Cut the allocation/zero-fill cost without changing pixels. Target: main-thread long task < 50 ms, scrub input-to-frame < 100 ms (measured with `qa/studio-bursts.mjs`, HEAVY=1 PROXY=1).

## Assumptions (no owner answer yet)
1. The owner's device reports `compositor: "cpu"` (unconfirmed; VM baseline is cpu). If it reports `gpu` this change is harmless but not the bottleneck.
2. No cargo on the VM: verification is CI (`web` workflow) plus browser QA on the built artifact.

## Change (step 1, this spec)
`Image::new` allocates with `vec![0.0; len]` (zeroed allocation) instead of reserve + `resize`. Same OOM behaviour (empty image).

## Success Criteria
- `cargo test -p filmcraft-render` and golden tests pass in CI (pixel-identical).
- Profile on the `latency` names build: `Vec::resize` + `Image::new` share of scrub time drops (tested, not estimated, only after CI + QA run).

## Boundaries
- Always: pixel-identical output; `unsafe_code = forbid` stays.
- Ask first / Never: touching `main`; changing export output.

## Out of Scope (Deferred)
- Buffer pool for `Image` reuse across frames (step 2, if step 1 is not enough).
- wasm SIMD for `over_black_row`.
- Worker + OffscreenCanvas (eframe is bound to the main thread inside the iframe).

## Open Questions
- Owner's `filmcraft.info()` output (`compositor`, `backend`).
