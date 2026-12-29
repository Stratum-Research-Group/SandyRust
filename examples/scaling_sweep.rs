//! P2-18 scaling sweep: attention (T=64..512) and GEMM (N=64..256) in pure Rust.

use sandy_rust::attention::attention_ref;
use sandy_rust::attention::flash::flash_attention;
use sandy_rust::config::Config;
use sandy_rust::gemm::gemm;
use sandy_rust::model::Model;
use sandy_rust::tensor::ops::matmul;
use sandy_rust::tensor::Tensor;
use std::hint::black_box;
use std::time::Instant;

fn median_us<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut s = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        s.push(t0.elapsed().as_nanos() as f64 / 1000.0);
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    s[s.len() / 2]
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn main() {
    println!("=== SandyRust Scaling Sweep (P2-18) ===");
    println!("--- GEMM [N x N x N] ---");
    for &n in &[64usize, 128, 256] {
        let a = Tensor::from_vec(&[n, n], vec![0.1f32; n * n]).unwrap();
        let b = Tensor::from_vec(&[n, n], vec![0.2f32; n * n]).unwrap();
        let r = matmul(&a, &b).unwrap();
        let g = gemm(&a, &b).unwrap();
        let err = max_abs(r.data(), g.data());
        let iters = if n <= 128 { 20 } else { 5 };
        let t_ref = median_us(2, iters, || { black_box(matmul(black_box(&a), black_box(&b)).unwrap()); });
        let t_opt = median_us(2, iters, || { black_box(gemm(black_box(&a), black_box(&b)).unwrap()); });
        println!("N={n:3} | max_abs={err:.2e} | ref={t_ref:8.1}us | tiled={t_opt:8.1}us | speedup={:.2}x", t_ref / t_opt.max(0.001));
    }

    println!("--- Attention [T, dh=32] ---");
    let dh = 32usize;
    for &t in &[64usize, 128, 256, 512, 1024, 2048, 4096, 8192] {
        let q = Tensor::from_vec(&[t, dh], vec![0.05f32; t * dh]).unwrap();
        let k = Tensor::from_vec(&[t, dh], vec![0.05f32; t * dh]).unwrap();
        let v = Tensor::from_vec(&[t, dh], vec![0.05f32; t * dh]).unwrap();
        let valid = vec![true; t];
        let iters = if t <= 128 { 20 } else if t <= 512 { 5 } else { 2 };
        if t <= 512 {
            let r = attention_ref(&q, &k, &v, &valid, &valid, 0).unwrap();
            let f = flash_attention(&q, &k, &v, &valid, &valid, 0, None, 16, 16).unwrap();
            let err = max_abs(r.0.data(), f.0.data());
            let t_ref = median_us(2, iters, || { black_box(attention_ref(black_box(&q), black_box(&k), black_box(&v), black_box(&valid), black_box(&valid), 0).unwrap()); });
            let t_opt = median_us(2, iters, || { black_box(flash_attention(black_box(&q), black_box(&k), black_box(&v), black_box(&valid), black_box(&valid), 0, None, 16, 16).unwrap()); });
            println!("T={t:4} | max_abs={err:.2e} | ref={t_ref:8.1}us | flash={t_opt:8.1}us | speedup={:.2}x", t_ref / t_opt.max(0.001));
        } else {
            let t_opt = median_us(1, iters, || { black_box(flash_attention(black_box(&q), black_box(&k), black_box(&v), black_box(&valid), black_box(&valid), 0, None, 16, 16).unwrap()); });
            println!("T={t:4} | flash={t_opt:8.1}us ({:.2} ms)", t_opt / 1000.0);
        }
    }

    println!("--- Multi-Size Model Forward [T=16] ---");
    for &(label, d_model, n_layers, n_heads, d_ff) in &[
        ("~0.89M", 128usize, 4usize, 4usize, 512usize),
        ("~10M", 256usize, 8usize, 8usize, 1024usize),
    ] {
        let mut cfg = Config::reference_v2();
        cfg.d_model = d_model;
        cfg.n_layers = n_layers;
        cfg.n_q_heads = n_heads;
        cfg.n_kv_heads = n_heads;
        cfg.d_ff = d_ff;
        cfg.validate().unwrap();
        let m = Model::init(&cfg).unwrap();
        let toks = [3u32; 16];
        let t_fwd = median_us(1, 3, || { black_box(m.forward(black_box(&toks), None).unwrap()); });
        println!("{label} (params={}) | forward(T=16)={:.2} ms", cfg.param_count().unwrap(), t_fwd / 1000.0);
    }
}
