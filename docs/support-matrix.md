# SandyRust Extension Support Matrix (X1–X17)

Baseline: `b973f3cfa95b6ced89f0c844abcdb7f67c0a5405` + P0 updates (`docs/merged-plan-2026-12-26.md`).

Legend:
- **supported**: wired into the path and covered by a test
- **partial**: wired in part or missing real-model/full-path parity
- **standalone**: module and unit/integration test exist, central dispatch unconfirmed
- **n/a**: not applicable to the extension

| Ext | Feature | Training | Backward | Inference | KV Cache | Checkpoint | Test File |
|---|---|---|---|---|---|---|---|
| X1 | Grouped-query attention (GQA/MQA) | supported | supported | supported | supported | supported | `tests/test_x1_gqa.rs` |
| X2 | Untied embeddings | supported | supported | supported | supported | supported | `tests/test_x2_untied.rs` |
| X3 | Per-head QK-normalization | supported | supported | supported | supported | supported | `tests/test_x3_qknorm.rs` |
| X4 | Extended RoPE (Linear / YaRN) | supported (P0-05) | supported (P0-05) | supported | supported | partial | `tests/test_x4_rope.rs` |
| X5 | Cache-blocked CPU GEMM | n/a | n/a | supported | supported | n/a | `tests/test_x5_gemm.rs` |
| X6 | Scratch arena allocator (`unsafe` isolated) | standalone | n/a | standalone | standalone | n/a | `tests/test_x6_arena.rs` |
| X7 | Chunked cross-entropy loss | supported | supported | n/a | n/a | n/a | `tests/test_x7_loss.rs` |
| X8 | Tiled FlashAttention-2 | n/a | n/a | supported | partial | n/a | `tests/test_x8_flash.rs` |
| X9 | BPE tokenizer & streaming | standalone | n/a | standalone | n/a | n/a | `tests/test_x9_bpe.rs` |
| X10 | Mixed precision (FP16/BF16) & loss scaling | standalone | standalone | n/a | n/a | standalone | `tests/test_x10_precision.rs` |
| X11 | Paged KV cache & rollback | n/a | n/a | n/a | standalone | n/a | `tests/test_x11_paged_kv.rs` |
| X12-E | Entropy-feedback adaptive sampling | n/a | n/a | supported | n/a | n/a | `tests/test_x12e_sampling.rs` |
| X13 | Activation hooks & residual steering | n/a | n/a | supported | supported | n/a | `tests/test_x13_hooks.rs` |
| X14 | Perturbation evaluation | n/a | n/a | supported | n/a | n/a | `tests/test_x14_eval.rs` |
| X15 | LoRA adapters | standalone | standalone | standalone | n/a | standalone | `tests/test_x15_lora.rs` |
| X16 | Associative memory | standalone | standalone | standalone | n/a | standalone | `tests/test_x16_memory.rs` |
| X17 | Pretrained weight import (Safetensors/RIMP) | n/a | n/a | partial (GX17-5 NOT_RUN) | partial | supported | `tests/test_x17_import.rs` |

*Note: Upgrade `standalone`/`partial` cells to `supported` only after end-to-end dispatch tests (P1 items 08–14) pass.*

## Core Dispatch Audit (P1-08)

References to `ext_x*` boolean flags in `src/model.rs`, `src/autodiff.rs`, `src/cache.rs`, and `src/generation.rs`:

| Flag | Core Dispatch Files |
|---|---|
| `ext_x1_gqa` | *(structural via `n_kv_heads`)* |
| `ext_x2_untied_embeddings` | *(structural via `tied_embeddings`)* |
| `ext_x3_qk_norm` | `src/model.rs`, `src/autodiff.rs` |
| `ext_x4_rope` | `src/model.rs`, `src/autodiff.rs`, `src/cache.rs` |
| `ext_x5_gemm` | `src/model.rs`, `src/cache.rs` |
| `ext_x7_chunked_loss` | `src/autodiff.rs` |
| `ext_x8_flash_attn` | `src/model.rs` |
| `ext_x17_import` | `src/generation.rs` |
| `ext_x6_arena`, `ext_x9_bpe`, `ext_x10_mixed_precision`, `ext_x11_paged_kv`, `ext_x12e_entropy_sampling`, `ext_x13_hooks`, `ext_x13_edit`, `ext_x15_lora`, `ext_x16_memory` | `NONE` (standalone module APIs) |
