# SandyRust Reproducible Research & Engineering Study

Date: 2026-12-29  
Baseline commit: `b973f3cfa95b6ced89f0c844abcdb7f67c0a5405` (`main`)  
Milestone commit: `67ed8a8` (pushed to `github/main`)  
Toolchain: `rustc 1.98.1 (48a229cea 2026-09-01)` (stable default); `rustc 1.103.0-nightly (6f5af70d5 2026-12-25)` (optional `simd-exp` only)  
Host: `x86_64-unknown-linux-gnu`, `12` CPUs  

---

## 1. Provenance & Safety Policy

- Crate root `src/lib.rs` enforces `#![deny(unsafe_code)]`; `#[allow(unsafe_code)]` is scoped strictly to `pub mod arena` (`src/arena/mod.rs`), with `// SAFETY:` invariants on all 5 `unsafe` sites.
- Miri is not installed locally and remains an open check for `src/arena/mod.rs`.
- `gx17()` in `src/import/mod.rs` reports `PARTIAL` when `GX17-5` is `NOT_RUN`, preventing silent false-green badges.
- `.github/workflows/ci.yml` logs commit SHA, `rustc`/`cargo` versions, host target, and command, and uploads `artifacts/` keyed by `${{ github.sha }}`.

## 2. Independent Model Validation (SmolLM2-135M, X17)

Command:
```bash
target/release/sandy_rust import --model-dir models/smollm2_135m_hf --out models/smollm2_135m_fresh.rimp
target/release/sandy_rust import-parity --import models/smollm2_135m_fresh.rimp --fixture fixtures/x17_smollm2_135m.json --atol 0.001
```
Reference fixture generated with `torch 2.16.0+cpu` / `transformers 5.27.1` on `models/smollm2_135m_hf` (`vocab=49152`, `top1=258`, `greedy=[258, 924, 282, 260, 198, 1483, 1362, 281]`):

- Params: `134,515,008`
- `Max Absolute Logit Diff`: `6.1035156e-5` (`atol = 1e-3`)
- `Top-1 Agreement`: `1/1`
- `Greedy Continuation Matches`: `1/1`
- Status: **`PASS`**

## 3. Performance Baselines & Ablations

### Microbenchmarks (`cargo bench --bench bench_primitives`)
- `GEMM [64x64x64]` (`max_abs=0.00e0`): ref `32.55 us` vs tiled `20.32 us` (`1.60x`)
- `Attn [T=64, dh=32]` (`max_abs=6.33e-8`): ref `77.34 us` vs flash `36.15 us` (`2.14x`)
- `RMSNorm [64x256]`: `11.58 us`
- `RoPE [64x32]`: `21.84 us`
- `LossBwd [T=32, d=32, chunk=8]` (`loss_err=0.00e0`, `grad_err=4.77e-7`): full `663.46 us` vs chunked `639.98 us` (`1.04x`)

### Nightly `std::simd` Experiment (`--features simd-exp`, `rustc 1.103.0-nightly`)
- Default flags: `simd_f32x8` `32.83 us` vs ref `33.02 us` (`1.01x`) vs tiled `19.84 us` (**`0.60x` slower**)
- `-C target-cpu=native`: `simd_f32x8` `25.46 us` vs ref `125.78 us` (`4.94x`) vs tiled `14.89 us` (**`0.58x` slower**)
- **Decision (P3-22):** Keep default CPU reference on **stable Rust, zero dependencies**. Target **`cutile-rs`** (stable 1.89+, CUDA 13.3, `sm_80+`) for the GPU backend. **V100 (`sm_70`)** is explicitly **CPU-only / out of scope**.

### Scaling Sweep (`cargo run --release --example scaling_sweep`)
- GEMM (`max_abs=0.00e0`, host-specific on 12-core `x86_64`): `N=64` `1.62x`, `N=128` `1.16x`, `N=256` `0.93x` (note: on 1-core hosts `N=256` is `1.10x` faster)
- Attention: `T=64` `1.64x`, `T=128` `1.65x`, `T=256` `1.62x`, `T=512` `1.64x` (`max_abs <= 5.44e-7`)

### End-to-End Workload Profile (`cargo run --release --example profile_workload`)
- Prefill (`T=32`): `4.17 ms` (`7,675.8 tok/s`)
- Decode (`KVCache`, 32 steps): `19.98 ms` (`1,601.5 tok/s`)
- Train (`loss_and_grad`, `T=32`): `27.84 ms/step` (`1,149.3 tok/s`)

## 4. Research Probes (X13, X16, Geometry, Quantization)

| Probe | Command | Key Result |
|---|---|---|
| **P3-23 Controlled Memory (X16)** | `cargo run --release --example x16_memory_control` | `enabled`: `read_norm=0.2000`, `cos=1.0000`; `disabled`: `0.0000`; `reset`: `0.0000` |
| **P3-24 Intervention (X13)** | `cargo run --release --example x13_x14_intervention` | passive control: `max_abs=0.00e0`, `l2=0.00e0`, `top1_flip=false`; `L0 ResidPre` steer: `max_abs=8.50e-1`, `l2=4.55e0`, `top1=9->9` |
| **P3-25 Representation Geometry** | `cargo run --release --example representation_geometry` | `L0 PR=13.154`, `L1 PR=12.912 (cos=0.9128)`, `L2 PR=12.548 (cos=0.9068)`, `L3 PR=11.532 (cos=0.9122)` |
| **P3-26 Weight Quantization** | `cargo run --release --example quantization_eval` | FP32 `3,545,088 B`; INT8 `909,196 B` (`3.90x`, `err=1.32e-2`, `top1=16/16`); INT4 `557,808 B` (`6.36x`, `err=1.79e-1`, `top1=16/16`) |

## 5. Limitations & Open Follow-Ups

- Miri is not installed locally; `src/arena/mod.rs` remains unverified under Miri.
- `P2-16` / `P2-19` do not yet measure peak RSS memory or CPU utilization.
- `P2-18` sweeps up to `T=512` / `N=256`; larger `T=8192` and multi-size model sweeps remain open.
- `P3-26` evaluates simulated dequantized weights, not packed INT8/INT4 GEMM kernels.
- `P3-23` / `P3-24` / `P3-25` / `P3-26` were run on **untrained random initialization** (`reference_v2`), so geometry reflects init geometry and `16/16` top-1 quantization agreement is on random-init logits; multi-seed trained-model sweeps remain open.
