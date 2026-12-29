//! P3-25: Representation geometry probe using X13 hooks on `reference_v2`.
//! Computes participation ratio (effective rank) = tr(C)^2 / ||C||_F^2 and
//! adjacent-layer cosine similarity (residual drift).

use sandy_rust::config::Config;
use sandy_rust::hooks::{ActivationSink, HookContext, HookId, HookSite, RecordTiming};
use sandy_rust::model::Model;

fn participation_ratio(x: &[f32], t: usize, d: usize) -> f64 {
    // Center columns
    let mut mean = vec![0.0f64; d];
    for r in 0..t {
        for c in 0..d {
            mean[c] += x[r * d + c] as f64;
        }
    }
    for m in &mut mean {
        *m /= t as f64;
    }

    // Use Gram matrix G = X_c X_c^T [t x t] (fast when t <= d) for identical eigenvalues as covariance C.
    let mut tr = 0.0f64;
    let mut fro2 = 0.0f64;
    for i in 0..t {
        for j in 0..t {
            let mut dot = 0.0f64;
            for c in 0..d {
                let a = x[i * d + c] as f64 - mean[c];
                let b = x[j * d + c] as f64 - mean[c];
                dot += a * b;
            }
            if i == j {
                tr += dot;
            }
            fro2 += dot * dot;
        }
    }
    if fro2 <= 0.0 {
        0.0
    } else {
        (tr * tr) / fro2
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (fx, fy) = (x as f64, y as f64);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn main() {
    let mut cfg = Config::reference_v2();
    cfg.ext_x13_hooks = true;
    cfg.validate().unwrap();
    let model = Model::init(&cfg).unwrap();

    let tokens: Vec<u32> = (0..16).map(|i| 3 + (i * 5) % 200).collect();
    let mut ctx = HookContext::new();
    for l in 0..cfg.n_layers {
        ctx = ctx.with_record(HookId::layer(l as u16, HookSite::ResidPre), RecordTiming::PreEdit);
    }
    let mut sink = ActivationSink::new(16 * 1024 * 1024).unwrap();
    let _ = model.forward_with_hooks(&tokens, None, Some(&ctx), Some(&mut sink)).unwrap();

    println!("=== SandyRust Representation Geometry (P3-25, reference_v2, T=16) ===");
    let mut prev: Option<Vec<f32>> = None;
    for l in 0..cfg.n_layers {
        let h = HookId::layer(l as u16, HookSite::ResidPre);
        let tens = sink.get(&h, RecordTiming::PreEdit).unwrap();
        let pr = participation_ratio(tens.data(), tokens.len(), cfg.d_model);
        let sim_str = match &prev {
            Some(p) => format!("{:.4}", cosine(p, tens.data())),
            None => "n/a".to_string(),
        };
        println!("layer={l} | eff_rank(PR)={pr:.3} | cos_with_prev={sim_str}");
        prev = Some(tens.data().to_vec());
    }
}
