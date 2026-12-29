//! P2-19 end-to-end workload profiler: prefill latency, decode tok/s, and train tok/s.

use sandy_rust::autodiff::{loss_and_grad, Params};
use sandy_rust::cache::{forward_step, KVCache};
use sandy_rust::config::Config;
use sandy_rust::model::Model;
use std::hint::black_box;
use std::time::Instant;

fn peak_rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

fn main() {
    let cfg = Config::reference_v2();
    let model = Model::init(&cfg).unwrap();
    let params = Params::from_model(&model);
    let mut grads = params.zeros_like();
    let tokens: Vec<u32> = (0..32).map(|i| 3 + (i % 17)).collect();

    // 1. Prefill latency (T=32)
    let _ = model.forward(&tokens, None).unwrap();
    let prefill_iters = 10;
    let t0 = Instant::now();
    for _ in 0..prefill_iters {
        black_box(model.forward(black_box(&tokens), None).unwrap());
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0 / prefill_iters as f64;

    // 2. Decode throughput (32 steps via KVCache)
    let mut cache = KVCache::new(&cfg, model.fingerprint(), 1).unwrap();
    let t1 = Instant::now();
    for (pos, &tok) in tokens.iter().enumerate() {
        black_box(forward_step(black_box(&model), tok, pos, &mut cache).unwrap());
    }
    let decode_s = t1.elapsed().as_secs_f64();
    let decode_tok_s = tokens.len() as f64 / decode_s.max(1e-9);

    // 3. Training throughput (loss_and_grad on T=32)
    let _ = loss_and_grad::<f32>(&cfg, &params, &tokens, 1.0, &mut grads).unwrap();
    let train_iters = 5;
    let t2 = Instant::now();
    for _ in 0..train_iters {
        grads.zero();
        black_box(
            loss_and_grad::<f32>(
                black_box(&cfg),
                black_box(&params),
                black_box(&tokens),
                1.0,
                black_box(&mut grads),
            )
            .unwrap(),
        );
    }
    let train_s = t2.elapsed().as_secs_f64() / train_iters as f64;
    let train_tok_s = tokens.len() as f64 / train_s.max(1e-9);

    println!("=== SandyRust Workload Profile (P2-19, reference_v2, T=32) ===");
    println!("prefill_ms={prefill_ms:.2} ({:.1} tok/s)", tokens.len() as f64 * 1000.0 / prefill_ms.max(1e-9));
    println!("decode_tok_s={decode_tok_s:.1} (32 steps in {:.2} ms)", decode_s * 1000.0);
    println!("train_tok_s={train_tok_s:.1} (step in {:.2} ms)", train_s * 1000.0);
    if let Some(rss) = peak_rss_kb() {
        println!("peak_rss_kb={rss} ({:.2} MiB)", rss as f64 / 1024.0);
    }
}
