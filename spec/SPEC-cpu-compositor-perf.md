# Spec: CPU compositor allocation cost — V1 (tried, reverted)

## Objective
Where `filmcraft.info().compositor == "cpu"`, cut `Image::new` zero-fill cost on scrub. Targets: long task < 50 ms, scrub input-to-frame < 100 ms.

## Result (tested, VM: 1 CPU, software GL, 1024x576, heavy 1080p clip, proxies on, `qa/studio-bursts.mjs`)
Step 1 `Image::new` -> `vec![0.0; len]` (branch cpu-perf commit 3212a9b, CI run 50064562848): NO gain, reverted (9fea094).
- `Image::new` 997 ms self -> `__rdl_alloc_zeroed` 1482 ms (the zeroing moved into dlmalloc, still a memset on reused wasm memory).
- scrub-playhead bursts >50 ms: 25 -> 15, max burst 144 -> 198 ms; import 15 -> 17 (run-to-run noise on this VM is about this size, so: no measurable change).
- Remaining hot spots: `over_black_row` 2.5-2.7 s, `drawWithFit` 1.7 s, dlmalloc malloc 1.0 s.

## Open (next, not done)
- Reuse frame buffers across frames (pool) instead of allocate+zero: the only way to remove the memset; needs profile of callers (`Image::new` call sites in `lib.rs` compositing).
- SIMD/other layout for `over_black_row` (LUT gather is scalar).
- Needs the owner's device `filmcraft.info()` first: if `compositor: "gpu"` none of this matters there.
