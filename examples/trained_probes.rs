//! 10-step single-sequence memorization smoke check on `reference_v2` (not a held-out eval):
//! Trains on one 16-token sequence, then checks INT8 weight-quantization logit error.

use sandy_rust::autodiff::{loss_and_grad, Params};
use sandy_rust::config::Config;
use sandy_rust::hooks::{ActivationSink, HookContext, HookId, HookSite, RecordTiming};
use sandy_rust::model::Model;

fn quantize_per_row_int8(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w.len()];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let s = (row.iter().map(|x| x.abs()).fold(0.0f32, f32::max) / 127.0).max(1e-12);
        for c in 0..cols {
            let q = (row[c] / s).round().clamp(-127.0, 127.0) as i8;
            out[r * cols + c] = q as f32 * s;
        }
    }
    out
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn main() {
    let mut cfg = Config::reference_v2();
    cfg.ext_x13_hooks = true;
    cfg.validate().unwrap();

    let model = Model::init(&cfg).unwrap();
    let mut params = Params::from_model(&model);
    let mut grads = params.zeros_like();
    let tokens: Vec<u32> = (0..16).map(|i| 3 + (i * 5) % 200).collect();

    let mut loss0 = 0.0f32;
    let mut loss_end = 0.0f32;
    let lr = 0.005f32;
    for step in 0..10 {
        grads.zero();
        let out = loss_and_grad::<f32>(&cfg, &params, &tokens, 1.0, &mut grads).unwrap();
        if step == 0 {
            loss0 = out.loss_sum / out.n_valid as f32;
        }
        loss_end = out.loss_sum / out.n_valid as f32;
        for (p, g) in params.data.iter_mut().zip(grads.data.iter()) {
            for (pi, &gi) in p.iter_mut().zip(g.iter()) {
                *pi -= lr * gi;
            }
        }
    }

    let trained = params.to_model(&cfg).unwrap();
    let mut ctx = HookContext::new();
    for l in 0..cfg.n_layers {
        ctx = ctx.with_record(HookId::layer(l as u16, HookSite::ResidPre), RecordTiming::PreEdit);
    }
    let mut sink = ActivationSink::new(16 * 1024 * 1024).unwrap();
    let base_logits = trained.forward_with_hooks(&tokens, None, Some(&ctx), Some(&mut sink)).unwrap();

    let mut p_int8 = params.clone();
    for (p, shape) in p_int8.data.iter_mut().zip(params.shapes.iter()) {
        if shape.len() == 2 {
            *p = quantize_per_row_int8(p, shape[0], shape[1]);
        }
    }
    let m_int8 = p_int8.to_model(&cfg).unwrap();
    let l_int8 = m_int8.forward(&tokens, None).unwrap();
    let err8 = max_abs(base_logits.data(), l_int8.data());

    println!("=== SandyRust Trained-Model Probes (10 steps, reference_v2, T=16) ===");
    println!("train_loss: step0={loss0:.4} -> step9={loss_end:.4}");
    println!("trained INT8 max_logit_err={err8:.2e}");
}
