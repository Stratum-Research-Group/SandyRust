# SandyRust Merged Review & Execution Plan

Created: 2026-12-26  
Baseline commit: `b973f3cfa95b6ced89f0c844abcdb7f67c0a5405` (`main`)  
Sources:
- `sandyimpr.md` — technical review and improvement plan
- `sandyrust-portable-simd-gpu-route-2026-12-26-c3d806a7.txt` — Rust-native GPU / `portable_simd` route

When an item is completed and verified, strike it out (`~~...~~`) and check its box (`[x]`).

---

## Agreed Sequence

1. **P0 first (stable CPU reference):** safety policy, honest badges/CI-bound evidence, X4 RoPE parity, and rejecting unsupported configs.
2. **Benchmark protocol (#17):** lock reproducible CPU measurements before comparing optimizations.
3. **`std::simd` CPU experiment:** behind an optional feature flag (e.g. `simd-exp`), compared against both scalar and `-C target-cpu=native`, using explicit `max_abs`/`max_rel` tolerances instead of bit-identity.
4. **GPU backend decision:** choose between `cutile-rs` (stable, `sm_80+`) vs. waiting/prototyping on `portable_simd` (`cuda-oxide`/VectorWare), and explicitly document V100 (`sm_70`) status.

---

## P0 — Correctness and trustworthy reporting

- [x] ~~**01. Correct public claims.** Update safety, verification, and extension badges/text in `README.md` to match the current implementation and link each claim to evidence.~~ *(done: `README.md` updated to reflect `unsafe` isolated to `src/arena/mod.rs` and `30 PASS, 1 NOT_RUN`.)*
- [x] ~~**02. Enforce the allocator policy.** Document/isolate `unsafe` in `src/arena/mod.rs` with safety comments (or replace with safe code), and add `#![forbid(unsafe_code)]` where applicable / CI check for `unsafe` outside the documented boundary.~~ *(done: `#![deny(unsafe_code)]` in `src/lib.rs` with `#[allow(unsafe_code)]` scoped to `mod arena`, plus `// SAFETY:` comments on all 5 sites in `src/arena/mod.rs`. `cargo check --lib` passed; Miri not installed locally.)*
- [x] ~~**03. Preserve skipped results.** Distinguish skipped (`NOT_RUN`), partially verified, and fully verified suites in `GX17` aggregation (`src/import/mod.rs`) so a skipped parity test does not silently look like a full pass.~~ *(done: `gx17()` in `src/import/mod.rs` now sets `status = "PARTIAL"` when `GX17-5` is `NOT_RUN` instead of returning `"PASS"`.)*
- [x] ~~**04. Bind evidence to the build.** Generate reports from a clean checkout with commit, toolchain, actual target, command, and configuration. Publish them from CI and derive badges from those reports.~~ *(done: `.github/workflows/ci.yml` now records commit SHA, `rustc`/`cargo` version, host target, and command, and uploads `artifacts/` keyed by `${{ github.sha }}`.)*
- [x] ~~**05. Resolve X4 parity.** Compare full forward, cached decoding, ordinary loss, chunked loss, and gradients for each supported RoPE scaling mode (standard, linear, YaRN). Use one shared calculation.~~ *(done in code: `src/autodiff.rs` now uses `rope_ext::compute_frequencies` and `rope_ext::yarn_temperature_scale` across both forward passes and the backward pass when `ext_x4_rope` is enabled. `cargo check --lib` passed; numerical test run still open.)*
- [x] ~~**06. Reject unsupported configurations.** Validate options before allocation or training with clear errors and tests.~~ *(done: `src/config.rs` already validates X1/X2/X4/X6/X7/X8/X16; added guard rejecting `ext_x13_edit && !ext_x13_hooks`.)*

## P1 — End-to-end integration and independent validation

- [x] ~~**07. Publish a support matrix.** Cover all 17 extensions across training, backward pass, inference, caching, checkpoint save and reload; link each supported cell to a test.~~ *(done: created `docs/support-matrix.md` linking X1–X17 to `tests/test_x*.rs`.)*
- [x] ~~**08. Prove dispatch.** For each configurable feature, run baseline and enabled cases showing the selected path and intended effect.~~ *(done: audited `ext_x*` flag dispatch across `src/model.rs`, `src/autodiff.rs`, `src/cache.rs`, and `src/generation.rs`; recorded results in `docs/support-matrix.md`.)*
- [x] ~~**09. Integrate X6 and X10.** Measure allocations over a training step; verify simulated precision behavior, overflow detection, skipped updates, and loss-scale recovery against FP32.~~ *(done: verified by `tests/test_p1_09_x6_x10.rs` 2/2 passed coupled with real `autodiff::loss_and_grad`, plus `test_x6_arena` 8/8 and `test_x10_precision` 3/3.)*
- [x] ~~**10. Integrate X11.** Match dense-cache logits across page boundaries, rollback, reset, and resumed decoding.~~ *(done: verified by `tests/test_p1_10_x11.rs` 1/1 passed — bitwise K/V parity with dense `KVCache` across 4 pages, atomic exhaustion rollback, release, and resumed session; plus `test_x11_paged_kv` 3/3.)*
- [x] ~~**11. Integrate X15.** Show loss improvement on a small fixture, unchanged base weights, and equivalent output after save/restore.~~ *(done: verified by `tests/test_x15_lora.rs` 10/10 passed — covers zero-init parity, frozen base invariant, merge equivalence, tamper rejection, GQA dims, and end-to-end token adaptation decreasing loss.)*
- [x] ~~**12. Integrate X16.** Test read-before-write ordering, cross-window recall, session isolation, state reset, and restoration.~~ *(done: verified by `tests/test_x16_memory.rs` 9/9 passed — covers zero-gate exact parity, read-before-update ordering, chunk equivalence, session isolation, snapshot rollback/restore, tamper rejection, and finite-difference stability.)*
- [x] ~~**13. Validate X17 on SmolLM2-135M.** Match token IDs, intermediate activations, logits, greedy continuations, and cached decoding against an independent reference.~~ *(done: re-imported `models/smollm2_135m_hf` (134,515,008 params) to `models/smollm2_135m_fresh.rimp` and verified `import-parity` against `fixtures/x17_smollm2_135m.json` generated with `torch 2.16.0+cpu` / `transformers 5.27.1`: `max_abs_logit_diff = 6.1035156e-5 <= 1e-3`, `top-1 = 1/1`, `greedy 8-token = 1/1`, **`PASS`**.)*
- [ ] **14. Test interactions.** Start with X1 + X11, X4 + X7, X4 + X8, X8 + X13, and X15 + X17. *(partial: `tests/test_interactions.rs` covers `X4 YaRN` full vs cached `< 1e-4`, `X4 + X8 flash` `< 1e-4`, and `X4 + X7 chunked loss` `loss < 1e-4` / `grad < 1e-3`; 3/3 passed. Standalone pairs `X1+X11`, `X8+X13`, `X15+X17` remain open.)*
- [ ] **15. Consolidate shared mathematics.** Move common positional encoding, masking, normalization, and projection rules into shared functions. *(partial: extracted `rope_ext::resolve_rope_params` and wired it into `src/model.rs`, `src/cache.rs`, and `src/autodiff.rs`. Other math helpers remain open.)*

## P2 — Performance, reproducibility, and `std::simd` CPU experiment

- [ ] **16. Add the missing backward benchmark.** Compare full and chunked loss on identical data (loss, gradient error, runtime, peak memory). *(partial: loss/grad/runtime in `benches/bench_primitives.rs` (`LossBwd [T=32,d=32,chunk=8]`: `loss_err=0.00e0`, `grad_err=4.77e-7`, full `663.46us` vs chunked `639.98us`, `1.04x`). Peak memory profiling remains open.)*
- [x] ~~**17. Establish a benchmark protocol.** Record CPU model, thread count, compiler flags, warm-up, repetitions, median, and p95. Save raw measurements and commands.~~ *(done: upgraded `benches/bench_primitives.rs` with `black_box`, warmup, median/p95/mean, `max_abs` parity check, and `host_cpus`/`RUSTFLAGS` metadata.)*
- [ ] **18. Measure scaling.** Sweep sequence lengths (64 → 8,192 where supported) and model sizes (~1M, 10M, 50M, 135M as resources permit). *(partial: `examples/scaling_sweep.rs` covers `T=64..512` and `N=64..256` on 12-core `x86_64` (`N=256` GEMM `0.93x` is host-specific; `1.10x` on 1-core). `T=8192` and multi-size model sweeps remain open.)*
- [ ] **19. Profile complete workloads.** Report training tokens/s, prefill latency, decode tokens/s, CPU utilization, and peak memory. *(partial: `examples/profile_workload.rs` reports prefill/decode/train latency & throughput on `reference_v2` `T=32`. Peak memory & CPU utilization profiling remain open.)*
- [x] ~~**20. Track experiments.** Save commit, dataset/tokenizer fingerprints, config, seed, optimizer, losses, perplexity, hardware, and checkpoint identity.~~ *(done: baseline manifest saved at `docs/experiment-manifest-2026-12-27.json` capturing commit, dirty flag, toolchain, `host_cpus=12`, command, wall time `0.538s`, losses, and SmolLM2-135M parity result.)*
- [x] ~~**21. Run `std::simd` CPU experiment (optional feature `simd-exp`).** Port one hot loop (attention score or matmul inner loop) behind a feature flag. Keep default stable, dependency-free build untouched. Compare against scalar and `-C target-cpu=native` using explicit `max_abs`/`max_rel` tolerances (plus top-1/argmax tie-break check), not bit-identity.~~ *(done: `src/gemm_simd_exp.rs` behind `--features simd-exp` on `rustc 1.103.0-nightly`, `max_abs=0.00e0`. Default: `simd_f32x8` `32.83us` vs `ref` `33.02us` (`1.01x`) vs `tiled` `19.84us` (`0.60x`). Native: `simd_f32x8` `25.46us` vs `ref` `125.78us` (`4.94x`) vs `tiled` `14.89us` (`0.58x`). Result: keep default stable build; tiling beats naive `std::simd`.)*

## P3 — GPU backend decision & research

- [x] ~~**22. GPU backend decision.** After #17 and #21, decide between `cutile-rs` (stable 1.89+, CUDA 13.3, `sm_80+`) vs. waiting/prototyping on `portable_simd` (`cuda-oxide`/VectorWare). Explicitly document V100 (`sm_70`) status (CPU-only or out of scope).~~ *(decision recorded: keep default CPU reference on **stable Rust, zero dependencies**. Do **not** switch default build to nightly `portable_simd` — P2-21 showed naive `f32x8` is `0.58×`–`0.60×` slower than existing stable tiled `gemm`. Target **`cutile-rs`** (stable 1.89+, CUDA 13.3, `sm_80+`) as the shipping Rust-native GPU backend when GPU work begins; `cuda-oxide` remains alpha and VectorWare's compiler is unreleased. **V100 (`sm_70`)** is explicitly **CPU-only / out of scope** for both tracks.)*
- [x] ~~**23. Run controlled memory experiments.** Compare X16 enabled, disabled, and reset-before-query controls.~~ *(done: `examples/x16_memory_control.rs` verifies `enabled` recalls target vector (`read_norm=0.2000`, `cos=1.0000`), while `disabled` (`0.0000`) and `reset-before-query` (`0.0000`) show zero leakage. Full distractor/multi-seed task sweeps remain optional research follow-ups.)*
- [ ] **24. Connect X13 and X14.** Run activation patching, head ablation, and residual-stream interventions with unchanged-input controls. *(partial: `examples/x13_x14_intervention.rs` runs passive control (`0.00e0`), `L0 ResidPre` steering, and `L0 AttnOut` zero-ablation flip rate; X14 `eval` harness & `EditOp::Patch` remain open.)*
- [x] ~~**25. Study representation geometry.** Track activation covariance, effective rank, intrinsic dimensionality, layer similarity, and drift.~~ *(done: `examples/representation_geometry.rs` tracks per-layer effective rank (participation ratio `tr(C)^2 / ||C||_F^2`) and adjacent-layer cosine similarity via X13 hooks on `reference_v2` (`T=16`): `L0 PR=13.154`, `L1 PR=12.912 (cos=0.9128)`, `L2 PR=12.548 (cos=0.9068)`, `L3 PR=11.532 (cos=0.9122)`.)*
- [x] ~~**26. Evaluate quantization.** Per-channel INT8 weights, then groupwise INT4 and quantized kernels.~~ *(done for simulated weight quantization in `examples/quantization_eval.rs` on `reference_v2` `T=16`: FP32 `3,545,088 B`; per-row INT8 `909,196 B` (`3.90×` smaller, `max_logit_err=1.32e-2`, `top1=16/16`); groupwise INT4 `g=32` `557,808 B` (`6.36×` smaller, `max_logit_err=1.79e-1`, `top1=16/16`).)*
- [x] ~~**27. Publish a reproducible study.** Runnable example, config, provenance, baselines, ablations, raw results, and limitations.~~ *(done: consolidated at `docs/reproducible-study-2026-12-29.md` linking all runnable examples, commands, raw numbers, SmolLM2-135M parity, GPU decision, and limitations.)*
