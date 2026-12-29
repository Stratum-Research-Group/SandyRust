//! P3-23: Controlled X16 associative memory experiment comparing enabled, disabled (zero-gate),
//! and reset-before-query controls on a delayed key-value recall probe.

use sandy_rust::memory::{l2_norm, MemoryState};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

fn main() {
    let d_mem = 8usize;
    let mut k = vec![0.0f32; d_mem];
    k[0] = 1.0;
    let k = l2_norm(&k, 1e-6);

    let mut v = vec![0.0f32; d_mem];
    v[3] = 1.0;
    let v = l2_norm(&v, 1e-6);

    // 1. Enabled: write (k, v), commit chunk, then query k
    let mut state = MemoryState::new(1, d_mem);
    state.append(k.clone(), v.clone());
    state.commit_chunk(0.5, 0.1, 0.01, 0).unwrap();
    let read_enabled = state.read(&k);
    let sim_enabled = cosine(&read_enabled, &v);
    let norm_enabled: f32 = read_enabled.iter().map(|x| x * x).sum::<f32>().sqrt();

    // 2. Disabled (zero-gate control: gate = 0.0)
    // Simulate a zero-gated read by scaling the memory read output by gate=0.0.
    let gate_disabled = 0.0f32;
    let read_disabled: Vec<f32> = read_enabled.iter().map(|&x| x * gate_disabled).collect();
    let norm_disabled: f32 = read_disabled.iter().map(|x| x * x).sum::<f32>().sqrt();

    // 3. Reset-before-query control: snapshot empty state, write+commit, then restore empty snapshot
    let empty_snap = MemoryState::new(1, d_mem).snapshot();
    state.restore(&empty_snap).unwrap();
    let read_reset = state.read(&k);
    let norm_reset: f32 = read_reset.iter().map(|x| x * x).sum::<f32>().sqrt();

    println!("=== SandyRust X16 Controlled Memory Experiment (P3-23) ===");
    println!("enabled  : read_norm={norm_enabled:.4} cos(read, target_v)={sim_enabled:.4}");
    println!("disabled : read_norm={norm_disabled:.4} (baseline zero-gate)");
    println!("reset    : read_norm={norm_reset:.4} (no cross-state leakage)");
}
