//! Integration test for P1-10: X11 (PagedKvManager) parity against dense `KVCache`
//! across page boundaries, rollback/exhaustion, and session release/reset.

use sandy_rust::cache::{forward_step, KVCache};
use sandy_rust::config::Config;
use sandy_rust::model::Model;
use sandy_rust::paged_kv::PagedKvManager;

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
fn test_paged_kv_matches_dense_kv_across_page_boundaries_and_reset() {
    let cfg = tiny_cfg();
    let model = Model::init(&cfg).unwrap();
    let tokens = [3u32, 7, 11, 15, 2, 9, 13];
    let kv_dim = cfg.n_kv_heads * cfg.head_dim();

    let mut dense = KVCache::new(&cfg, model.fingerprint(), 1).unwrap();
    let mut dense_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let out = forward_step(&model, tok, pos, &mut dense).unwrap();
        dense_logits = out.data().to_vec();
    }
    assert!(dense_logits.iter().all(|x| x.is_finite()));

    // Mirror layer 0 dense K/V into PagedKvManager with block_size = 2 (4 pages for 7 tokens).
    let total_blocks = 4;
    let block_size = 2;
    let mut paged = PagedKvManager::new(total_blocks, block_size, kv_dim).unwrap();
    let mut session = paged.create_session();

    let dense_k = &dense.k[0].data()[..tokens.len() * kv_dim];
    let dense_v = &dense.v[0].data()[..tokens.len() * kv_dim];
    for pos in 0..tokens.len() {
        let row_k = &dense_k[pos * kv_dim..(pos + 1) * kv_dim];
        let row_v = &dense_v[pos * kv_dim..(pos + 1) * kv_dim];
        paged.append_kv(&mut session, row_k, row_v, 1).unwrap();
    }

    let (paged_k, paged_v) = paged.read_kv(&session).unwrap();
    assert_eq!(paged_k.as_slice(), dense_k, "paged K must match dense K bitwise");
    assert_eq!(paged_v.as_slice(), dense_v, "paged V must match dense V bitwise");
    assert_eq!(paged.pool.available_blocks(), 0);

    // Exhaustion append must fail atomically without corrupting existing tokens.
    let extra = vec![0.0f32; kv_dim * 2];
    assert!(paged.append_kv(&mut session, &extra, &extra, 2).is_err());
    let (paged_k_after, paged_v_after) = paged.read_kv(&session).unwrap();
    assert_eq!(paged_k_after.as_slice(), dense_k);
    assert_eq!(paged_v_after.as_slice(), dense_v);

    // Release returns all blocks to the pool so a fresh session can reuse them.
    paged.release_session(session).unwrap();
    assert_eq!(paged.pool.available_blocks(), total_blocks);

    let mut resumed = paged.create_session();
    paged
        .append_kv(&mut resumed, &dense_k[..kv_dim], &dense_v[..kv_dim], 1)
        .unwrap();
    let (rk, rv) = paged.read_kv(&resumed).unwrap();
    assert_eq!(rk.as_slice(), &dense_k[..kv_dim]);
    assert_eq!(rv.as_slice(), &dense_v[..kv_dim]);
}
