//! P3-26: Post-training quantization evaluation (per-row symmetric INT8 & groupwise INT4)
//! on `reference_v2` (886,272 params) measuring storage, logit error, and top-1 agreement.

use sandy_rust::autodiff::Params;
use sandy_rust::config::Config;
use sandy_rust::model::Model;

fn quantize_per_row_int8(w: &[f32], rows: usize, cols: usize) -> (Vec<f32>, usize) {
    let mut out = vec![0.0f32; w.len()];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let max_abs = row.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let scale = (max_abs / 127.0).max(1e-12);
        for c in 0..cols {
            let q = (row[c] / scale).round().clamp(-127.0, 127.0) as i8;
            out[r * cols + c] = q as f32 * scale;
        }
    }
    let bytes = w.len() + rows * 4; // 1 byte/elem + f32 scale per row
    (out, bytes)
}

fn quantize_groupwise_int4(w: &[f32], rows: usize, cols: usize, group: usize) -> (Vec<f32>, usize) {
    let mut out = vec![0.0f32; w.len()];
    let mut total_bytes = 0usize;
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut n_groups = 0usize;
        for chunk_start in (0..cols).step_by(group) {
            let chunk_end = (chunk_start + group).min(cols);
            let chunk = &row[chunk_start..chunk_end];
            let max_abs = chunk.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let scale = (max_abs / 7.0).max(1e-12);
            for (i, &val) in chunk.iter().enumerate() {
                let q = (val / scale).round().clamp(-7.0, 7.0) as i8;
                out[r * cols + chunk_start + i] = q as f32 * scale;
            }
            n_groups += 1;
        }
        // Per-row packed 4-bit storage (rounded up to whole bytes) + f32 scale per group
        total_bytes += cols.div_ceil(2) + n_groups * 4;
    }
    (out, total_bytes)
}

fn compare_logits(base: &[f32], test: &[f32], t: usize, v: usize) -> (f32, usize) {
    let max_err = base
        .iter()
        .zip(test.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mut agree = 0usize;
    for pos in 0..t {
        let b_row = &base[pos * v..(pos + 1) * v];
        let t_row = &test[pos * v..(pos + 1) * v];
        let ba = b_row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let ta = t_row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        if ba == ta {
            agree += 1;
        }
    }
    (max_err, agree)
}

fn main() {
    let cfg = Config::reference_v2();
    let model = Model::init(&cfg).unwrap();
    let params = Params::from_model(&model);
    let tokens: Vec<u32> = (0..16).map(|i| 3 + (i * 5) % 200).collect();
    let base_logits = model.forward(&tokens, None).unwrap();

    let fp32_bytes: usize = params.data.iter().map(|p| p.len() * 4).sum();

    let mut p_int8 = params.clone();
    let mut int8_bytes = 0usize;
    for (p, shape) in p_int8.data.iter_mut().zip(params.shapes.iter()) {
        if shape.len() == 2 {
            let (q, b) = quantize_per_row_int8(p, shape[0], shape[1]);
            *p = q;
            int8_bytes += b;
        } else {
            int8_bytes += p.len() * 4;
        }
    }
    let m_int8 = p_int8.to_model(&cfg).unwrap();
    let l_int8 = m_int8.forward(&tokens, None).unwrap();
    let (e8, a8) = compare_logits(base_logits.data(), l_int8.data(), tokens.len(), cfg.vocab_size);

    let mut p_int4 = params.clone();
    let mut int4_bytes = 0usize;
    for (p, shape) in p_int4.data.iter_mut().zip(params.shapes.iter()) {
        if shape.len() == 2 {
            let (q, b) = quantize_groupwise_int4(p, shape[0], shape[1], 32);
            *p = q;
            int4_bytes += b;
        } else {
            int4_bytes += p.len() * 4;
        }
    }
    let m_int4 = p_int4.to_model(&cfg).unwrap();
    let l_int4 = m_int4.forward(&tokens, None).unwrap();
    let (e4, a4) = compare_logits(base_logits.data(), l_int4.data(), tokens.len(), cfg.vocab_size);

    println!("=== SandyRust Quantization Evaluation (P3-26, reference_v2, T=16) ===");
    println!("FP32 : bytes={fp32_bytes} (1.00x)");
    println!("INT8 : bytes={int8_bytes} ({:.2}x smaller) | max_logit_err={e8:.2e} | top1={a8}/{}", fp32_bytes as f64 / int8_bytes as f64, tokens.len());
    println!("INT4 : bytes={int4_bytes} ({:.2}x smaller) | max_logit_err={e4:.2e} | top1={a4}/{}", fp32_bytes as f64 / int4_bytes as f64, tokens.len());

    // Simulated i8->f32 matvec check on a [64 x 64] matrix (dequantized f32 accumulation)
    let (m, k) = (64usize, 64usize);
    let x = vec![0.25f32; k];
    let w_f32: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let mut w_i8 = vec![0i8; m * k];
    let mut scales = vec![0.0f32; m];
    for r in 0..m {
        let row = &w_f32[r * k..(r + 1) * k];
        let s = (row.iter().map(|v| v.abs()).fold(0.0f32, f32::max) / 127.0).max(1e-12);
        scales[r] = s;
        for c in 0..k {
            w_i8[r * k + c] = (row[c] / s).round().clamp(-127.0, 127.0) as i8;
        }
    }
    let mut max_sim_err = 0.0f32;
    for r in 0..m {
        let ref_dot: f32 = (0..k).map(|c| x[c] * w_f32[r * k + c]).sum();
        let sim_dot: f32 = (0..k).map(|c| x[c] * (w_i8[r * k + c] as f32)).sum::<f32>() * scales[r];
        max_sim_err = max_sim_err.max((ref_dot - sim_dot).abs());
    }
    println!("Simulated i8->f32 matvec [64x64]: max_abs_err={max_sim_err:.2e}");
}
