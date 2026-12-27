//! Regression tests for core-dispatched extension interactions (P1-14).

use sandy_rust::autodiff::{loss_and_grad, Params};
use sandy_rust::cache::{forward_step, KVCache};
use sandy_rust::config::Config;
use sandy_rust::model::Model;

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_x4_yarn_forward_cached_parity() {
    let mut cfg = Config::rope_yarn_v2(128);
    cfg.n_layers = 2;
    cfg.d_model = 32;
    cfg.n_q_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.d_ff = 64;
    cfg.vocab_size = 260;
    cfg.max_seq_len = 64;
    cfg.validate().unwrap();

    let model = Model::init(&cfg).unwrap();
    let tokens = [3u32, 7, 11, 15, 2, 9];
    let full = model.forward(&tokens, None).unwrap();

    let mut cache = KVCache::new(&cfg, model.fingerprint(), 1).unwrap();
    let mut last_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let out = forward_step(&model, tok, pos, &mut cache).unwrap();
        last_logits = out.data().to_vec();
    }

    let t = tokens.len();
    let v = cfg.vocab_size;
    let full_last = &full.data()[(t - 1) * v..t * v];
    let diff = max_abs(full_last, &last_logits);
    assert!(diff < 1e-4, "X4 YaRN full vs cached max_abs={diff}");
}

#[test]
fn test_x4_yarn_plus_x8_flash_parity() {
    let mut cfg_ref = Config::rope_yarn_v2(128);
    cfg_ref.n_layers = 2;
    cfg_ref.d_model = 32;
    cfg_ref.n_q_heads = 2;
    cfg_ref.n_kv_heads = 2;
    cfg_ref.d_ff = 64;
    cfg_ref.vocab_size = 260;
    cfg_ref.max_seq_len = 64;
    cfg_ref.ext_x8_flash_attn = false;

    let mut cfg_flash = cfg_ref.clone();
    cfg_flash.ext_x8_flash_attn = true;
    cfg_flash.flash_br = 8;
    cfg_flash.flash_bc = 8;
    cfg_flash.validate().unwrap();

    let m_ref = Model::init(&cfg_ref).unwrap();
    let m_flash = Model::init(&cfg_flash).unwrap();
    let tokens = [1u32, 5, 9, 13, 17, 21, 25, 29];
    let out_ref = m_ref.forward(&tokens, None).unwrap();
    let out_flash = m_flash.forward(&tokens, None).unwrap();
    let diff = max_abs(out_ref.data(), out_flash.data());
    assert!(diff < 1e-4, "X4 YaRN + X8 flash max_abs={diff}");
}

#[test]
fn test_x4_yarn_plus_x7_chunked_loss_parity() {
    let mut cfg_std = Config::rope_yarn_v2(128);
    cfg_std.n_layers = 1;
    cfg_std.d_model = 16;
    cfg_std.n_q_heads = 2;
    cfg_std.n_kv_heads = 2;
    cfg_std.d_ff = 32;
    cfg_std.vocab_size = 260;
    cfg_std.max_seq_len = 32;
    cfg_std.ext_x7_chunked_loss = false;

    let mut cfg_chunk = cfg_std.clone();
    cfg_chunk.ext_x7_chunked_loss = true;
    cfg_chunk.chunk_size = 2;
    cfg_chunk.validate().unwrap();

    let m_std = Model::init(&cfg_std).unwrap();
    let m_chunk = Model::init(&cfg_chunk).unwrap();
    let p_std = Params::from_model(&m_std);
    let p_chunk = Params::from_model(&m_chunk);
    let mut g_std = p_std.zeros_like();
    let mut g_chunk = p_chunk.zeros_like();
    let tokens = [3u32, 4, 5, 6, 7];

    let out_std = loss_and_grad::<f32>(&cfg_std, &p_std, &tokens, 1.0, &mut g_std).unwrap();
    let out_chunk = loss_and_grad::<f32>(&cfg_chunk, &p_chunk, &tokens, 1.0, &mut g_chunk).unwrap();
    assert!(
        (out_std.loss_sum - out_chunk.loss_sum).abs() < 1e-4,
        "loss mismatch: {} vs {}",
        out_std.loss_sum,
        out_chunk.loss_sum
    );

    let mut max_g = 0.0f32;
    for (a, b) in g_std.data.iter().zip(g_chunk.data.iter()) {
        max_g = max_g.max(max_abs(a, b));
    }
    assert!(max_g < 1e-3, "grad max_abs={max_g}");
}
