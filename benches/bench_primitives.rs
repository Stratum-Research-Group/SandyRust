//! Zero-dependency microbenchmarks for core primitives (§2.2, §3.2, §3.3).
//! Protocol (P2-17): warmup, per-iteration samples, median/p95/mean, black_box,
//! and max_abs numerical parity check.

use sandy_rust::attention::attention_ref;
use sandy_rust::attention::flash::flash_attention;
use sandy_rust::autodiff::{loss_and_grad, Params};
use sandy_rust::config::Config;
use sandy_rust::gemm::gemm;
use sandy_rust::model::Model;
use sandy_rust::tensor::ops::{matmul, rms_norm, rope};
use sandy_rust::tensor::Tensor;
use std::hint::black_box;
use std::time::Instant;

struct Stats {
    mean_us: f64,
    median_us: f64,
    p95_us: f64,
}

fn summarize(samples_us: &mut [f64]) -> Stats {
    samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples_us.len();
    let mean_us = samples_us.iter().sum::<f64>() / n as f64;
    let median_us = if n % 2 == 1 {
        samples_us[n / 2]
    } else {
        (samples_us[n / 2 - 1] + samples_us[n / 2]) * 0.5
    };
    let p95_idx = ((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1);
    Stats {
        mean_us,
        median_us,
        p95_us: samples_us[p95_idx],
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn bench_fn<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos() as f64 / 1000.0);
    }
    summarize(&mut samples)
}

fn bench_matmul() {
    let (m, k, n) = (64, 64, 64);
    let ta = Tensor::from_vec(&[m, k], vec![0.1f32; m * k]).unwrap();
    let tb = Tensor::from_vec(&[k, n], vec![0.2f32; k * n]).unwrap();

    let ref_out = matmul(&ta, &tb).unwrap();
    let opt_out = gemm(&ta, &tb).unwrap();
    let max_err = max_abs_diff(ref_out.data(), opt_out.data());

    let s_ref = bench_fn(20, 300, || {
        let out = matmul(black_box(&ta), black_box(&tb)).unwrap();
        black_box(out);
    });
    let s_opt = bench_fn(20, 300, || {
        let out = gemm(black_box(&ta), black_box(&tb)).unwrap();
        black_box(out);
    });

    println!(
        "GEMM [64x64x64] max_abs={:.2e} | ref med={:.2}us p95={:.2}us mean={:.2}us | tiled med={:.2}us p95={:.2}us mean={:.2}us | speedup(med)={:.2}x",
        max_err,
        s_ref.median_us,
        s_ref.p95_us,
        s_ref.mean_us,
        s_opt.median_us,
        s_opt.p95_us,
        s_opt.mean_us,
        s_ref.median_us / s_opt.median_us.max(0.001)
    );

    #[cfg(feature = "simd-exp")]
    {
        let simd_out = sandy_rust::gemm_simd_exp::gemm_simd_exp(&ta, &tb).unwrap();
        let simd_err = max_abs_diff(ref_out.data(), simd_out.data());
        let s_simd = bench_fn(20, 300, || {
            let out = sandy_rust::gemm_simd_exp::gemm_simd_exp(black_box(&ta), black_box(&tb)).unwrap();
            black_box(out);
        });
        println!(
            "GEMM-SIMD [64x64x64] max_abs={:.2e} | simd_f32x8 med={:.2}us p95={:.2}us mean={:.2}us | vs_ref={:.2}x | vs_tiled={:.2}x",
            simd_err,
            s_simd.median_us,
            s_simd.p95_us,
            s_simd.mean_us,
            s_ref.median_us / s_simd.median_us.max(0.001),
            s_opt.median_us / s_simd.median_us.max(0.001)
        );
    }
}

fn bench_attention() {
    let (t, dh) = (64, 32);
    let q = Tensor::from_vec(&[t, dh], vec![0.05f32; t * dh]).unwrap();
    let k = Tensor::from_vec(&[t, dh], vec![0.05f32; t * dh]).unwrap();
    let v = Tensor::from_vec(&[t, dh], vec![0.05f32; t * dh]).unwrap();
    let valid = vec![true; t];

    let ref_out = attention_ref(&q, &k, &v, &valid, &valid, 0).unwrap();
    let opt_out = flash_attention(&q, &k, &v, &valid, &valid, 0, None, 16, 16).unwrap();
    let max_err = max_abs_diff(ref_out.0.data(), opt_out.0.data());

    let s_ref = bench_fn(20, 200, || {
        let out = attention_ref(
            black_box(&q),
            black_box(&k),
            black_box(&v),
            black_box(&valid),
            black_box(&valid),
            0,
        )
        .unwrap();
        black_box(out);
    });
    let s_opt = bench_fn(20, 200, || {
        let out = flash_attention(
            black_box(&q),
            black_box(&k),
            black_box(&v),
            black_box(&valid),
            black_box(&valid),
            0,
            None,
            16,
            16,
        )
        .unwrap();
        black_box(out);
    });

    println!(
        "Attn [T=64,dh=32] max_abs={:.2e} | ref med={:.2}us p95={:.2}us mean={:.2}us | flash med={:.2}us p95={:.2}us mean={:.2}us | speedup(med)={:.2}x",
        max_err,
        s_ref.median_us,
        s_ref.p95_us,
        s_ref.mean_us,
        s_opt.median_us,
        s_opt.p95_us,
        s_opt.mean_us,
        s_ref.median_us / s_opt.median_us.max(0.001)
    );
}

fn bench_rmsnorm_and_rope() {
    let (t, d) = (64, 256);
    let tx = Tensor::from_vec(&[t, d], vec![0.01f32; t * d]).unwrap();
    let tg = Tensor::from_vec(&[d], vec![1.0f32; d]).unwrap();
    let tr_in = Tensor::from_vec(&[t, 32], vec![0.02f32; t * 32]).unwrap();

    let s_norm = bench_fn(20, 500, || {
        let out = rms_norm(black_box(&tx), black_box(&tg), 1e-5).unwrap();
        black_box(out);
    });
    let s_rope = bench_fn(20, 500, || {
        let out = rope(black_box(&tr_in), 10000.0, 0).unwrap();
        black_box(out);
    });

    println!(
        "RMSNorm [64x256] med={:.2}us p95={:.2}us mean={:.2}us",
        s_norm.median_us, s_norm.p95_us, s_norm.mean_us
    );
    println!(
        "RoPE [64x32] med={:.2}us p95={:.2}us mean={:.2}us",
        s_rope.median_us, s_rope.p95_us, s_rope.mean_us
    );
}

fn bench_loss_backward() {
    let mut cfg_std = Config::reference_v2();
    cfg_std.n_layers = 1;
    cfg_std.d_model = 32;
    cfg_std.n_q_heads = 2;
    cfg_std.n_kv_heads = 2;
    cfg_std.d_ff = 64;
    cfg_std.vocab_size = 260;
    cfg_std.max_seq_len = 64;
    cfg_std.ext_x7_chunked_loss = false;

    let mut cfg_chunk = cfg_std.clone();
    cfg_chunk.ext_x7_chunked_loss = true;
    cfg_chunk.chunk_size = 8;

    let m_std = Model::init(&cfg_std).unwrap();
    let m_chunk = Model::init(&cfg_chunk).unwrap();
    let p_std = Params::from_model(&m_std);
    let p_chunk = Params::from_model(&m_chunk);
    let mut g_std = p_std.zeros_like();
    let mut g_chunk = p_chunk.zeros_like();
    let tokens: Vec<u32> = (0..32).map(|i| 3 + (i % 17)).collect();

    let out_std = loss_and_grad::<f32>(&cfg_std, &p_std, &tokens, 1.0, &mut g_std).unwrap();
    let out_chunk = loss_and_grad::<f32>(&cfg_chunk, &p_chunk, &tokens, 1.0, &mut g_chunk).unwrap();
    let loss_err = (out_std.loss_sum - out_chunk.loss_sum).abs();
    let mut grad_err = 0.0f32;
    for (a, b) in g_std.data.iter().zip(g_chunk.data.iter()) {
        grad_err = grad_err.max(max_abs_diff(a, b));
    }

    let s_std = bench_fn(5, 50, || {
        g_std.zero();
        let out = loss_and_grad::<f32>(
            black_box(&cfg_std),
            black_box(&p_std),
            black_box(&tokens),
            1.0,
            black_box(&mut g_std),
        )
        .unwrap();
        black_box(out.loss_sum);
    });
    let s_chunk = bench_fn(5, 50, || {
        g_chunk.zero();
        let out = loss_and_grad::<f32>(
            black_box(&cfg_chunk),
            black_box(&p_chunk),
            black_box(&tokens),
            1.0,
            black_box(&mut g_chunk),
        )
        .unwrap();
        black_box(out.loss_sum);
    });

    println!(
        "LossBwd [T=32,d=32,chunk=8] loss_err={:.2e} grad_err={:.2e} | full med={:.2}us p95={:.2}us mean={:.2}us | chunked med={:.2}us p95={:.2}us mean={:.2}us | speedup(med)={:.2}x",
        loss_err,
        grad_err,
        s_std.median_us,
        s_std.p95_us,
        s_std.mean_us,
        s_chunk.median_us,
        s_chunk.p95_us,
        s_chunk.mean_us,
        s_std.median_us / s_chunk.median_us.max(0.001)
    );
}

fn main() {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0);
    let rustflags = std::env::var("RUSTFLAGS").unwrap_or_else(|_| "<default>".to_string());
    println!("=== SandyRust Microbenchmarks (P2-17 Protocol) ===");
    println!("host_cpus={} rustflags={}", cpus, rustflags);
    bench_matmul();
    bench_attention();
    bench_rmsnorm_and_rope();
    bench_loss_backward();
    println!("==================================================");
}
