//! End-to-end integration test for P1-09: X6 (ScratchArena) and X10 (Mixed Precision & DynamicLossScaler)
//! coupled with a real `autodiff::loss_and_grad` training step.

use sandy_rust::arena::ScratchArena;
use sandy_rust::autodiff::{loss_and_grad, Params};
use sandy_rust::config::Config;
use sandy_rust::model::Model;
use sandy_rust::precision::{quantize_slice, DynamicLossScaler, Precision};

fn tiny_cfg() -> Config {
    let mut cfg = Config::reference_v2();
    cfg.n_layers = 1;
    cfg.d_model = 16;
    cfg.n_q_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.d_ff = 32;
    cfg.vocab_size = 260;
    cfg.max_seq_len = 32;
    cfg.validate().unwrap();
    cfg
}

#[test]
fn test_x6_arena_measures_step_allocations_and_resets() {
    let cfg = tiny_cfg();
    let model = Model::init(&cfg).unwrap();
    let params = Params::from_model(&model);
    let mut grads = params.zeros_like();
    let tokens = [3u32, 4, 5, 6, 7];

    let mut arena = ScratchArena::new(1024 * 1024).unwrap();
    assert_eq!(arena.offset(), 0);
    assert_eq!(arena.high_water_mark(), 0);

    let out = loss_and_grad::<f32>(&cfg, &params, &tokens, 1.0, &mut grads).unwrap();
    assert!(out.loss_sum.is_finite());

    // Allocate step gradient buffer snapshot in the arena and verify reuse across steps.
    let total_elems: usize = grads.data.iter().map(|g| g.len()).sum();
    {
        let mut snap = arena.alloc::<f32>(total_elems).unwrap();
        let dst = snap.as_mut_slice();
        let mut off = 0;
        for g in &grads.data {
            dst[off..off + g.len()].copy_from_slice(g);
            off += g.len();
        }
        assert_eq!(arena.allocation_count(), 1);
        assert!(arena.high_water_mark() >= total_elems * std::mem::size_of::<f32>());
    }
    let hwm_step1 = arena.high_water_mark();
    arena.reset();
    assert_eq!(arena.offset(), 0);
    assert_eq!(arena.high_water_mark(), hwm_step1);
}

#[test]
fn test_x10_dynamic_loss_scaler_on_real_step_with_overflow_and_recovery() {
    let cfg = tiny_cfg();
    let model = Model::init(&cfg).unwrap();
    let params = Params::from_model(&model);
    let mut grads_fp32 = params.zeros_like();
    let tokens = [3u32, 4, 5, 6, 7];

    // Baseline FP32 step
    loss_and_grad::<f32>(&cfg, &params, &tokens, 1.0, &mut grads_fp32).unwrap();
    let ref_g0: Vec<f32> = grads_fp32.data[0].clone();

    // 1. Finite scaled step with BF16 simulation unscales accurately.
    let init_scale = 128.0f32;
    let mut scaler = DynamicLossScaler::new(init_scale, 3, 2);
    let mut scaled_g0: Vec<f32> = ref_g0.iter().map(|&g| g * init_scale).collect();
    quantize_slice(&mut scaled_g0, Precision::BF16);
    let proceed = scaler.process_step(&mut scaled_g0).unwrap();
    assert!(proceed, "finite scaled step must proceed");
    assert_eq!(scaler.consecutive_skips, 0);

    let max_err = ref_g0
        .iter()
        .zip(scaled_g0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 2e-2, "BF16 simulated grad max_err={max_err}");

    // 2. Overflow step skips update and halves scale.
    let mut overflow_g = vec![0.0f32; 8];
    overflow_g[3] = f32::INFINITY;
    let proceed_ovf = scaler.process_step(&mut overflow_g).unwrap();
    assert!(!proceed_ovf, "overflow step must be skipped");
    assert_eq!(scaler.consecutive_skips, 1);
    assert_eq!(scaler.current_scale, init_scale * 0.5);

    // 3. Subsequent finite steps reset skip count and recover scale.
    let mut rec_g = vec![1.0f32; 8];
    assert!(scaler.process_step(&mut rec_g).unwrap());
    assert_eq!(scaler.consecutive_skips, 0);
    let mut rec_g2 = vec![1.0f32; 8];
    assert!(scaler.process_step(&mut rec_g2).unwrap());
    assert_eq!(scaler.current_scale, init_scale, "scale should recover after growth_interval=2");
}
