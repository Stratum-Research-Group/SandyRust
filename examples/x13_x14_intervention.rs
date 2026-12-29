//! P3-24: X13 activation hook + intervention with unchanged-input control and effect-size report.

use sandy_rust::config::Config;
use sandy_rust::hooks::{AblateKind, ActivationSink, EditOp, HookContext, HookId, HookSite, RecordTiming, SteerPosition};
use sandy_rust::model::Model;

fn metrics(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut max_abs = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_sq += (d as f64) * (d as f64);
    }
    (max_abs, sum_sq.sqrt() as f32)
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn main() {
    let mut cfg = Config::reference_v2();
    cfg.ext_x13_hooks = true;
    cfg.ext_x13_edit = true;
    cfg.validate().unwrap();

    let model = Model::init(&cfg).unwrap();
    let tokens = [3u32, 7, 11, 15, 2, 9];
    let v = cfg.vocab_size;
    let last_off = (tokens.len() - 1) * v;

    // 1. Baseline (no hooks)
    let base = model.forward(&tokens, None).unwrap();
    let base_last = &base.data()[last_off..last_off + v];
    let base_top1 = argmax(base_last);

    // 2. Unchanged-input passive recording control
    let hook = HookId::layer(0, HookSite::ResidPre);
    let rec_ctx = HookContext::new().with_record(hook.clone(), RecordTiming::PreEdit);
    let mut sink = ActivationSink::new(16 * 1024 * 1024).unwrap();
    let rec = model.forward_with_hooks(&tokens, None, Some(&rec_ctx), Some(&mut sink)).unwrap();
    let rec_last = &rec.data()[last_off..last_off + v];
    let (ctrl_max, ctrl_l2) = metrics(base_last, rec_last);

    // 3. Residual-stream steering intervention on layer 0 ResidPre
    let mut dir = vec![0.0f32; cfg.d_model];
    dir[0] = 1.0;
    let edit_ctx = HookContext::new().with_edit(EditOp::Steer {
        hook,
        direction: dir,
        alpha: 1.0,
        positions: SteerPosition::AllPositions,
        direction_id: "unit-e0".to_string(),
    });
    let steered = model.forward_with_hooks(&tokens, None, Some(&edit_ctx), None).unwrap();
    let str_last = &steered.data()[last_off..last_off + v];
    let str_top1 = argmax(str_last);
    let (eff_max, eff_l2) = metrics(base_last, str_last);

    println!("=== SandyRust X13 Intervention Report (P3-24) ===");
    println!("control (passive record): max_abs={ctrl_max:.2e} l2={ctrl_l2:.2e} top1_flip={}", base_top1 != argmax(rec_last));
    println!("steer   (L0 ResidPre e0): max_abs={eff_max:.2e} l2={eff_l2:.2e} top1={base_top1}->{str_top1} flip={}", base_top1 != str_top1);

    // 4. Zero-ablation on L0 HeadOut(0) across 3 prompts to measure flip rate
    let abl_hook = HookId::head(0, HookSite::HeadOut, 0);
    let abl_ctx = HookContext::new().with_edit(EditOp::Ablate {
        hook: abl_hook,
        kind: AblateKind::Zero,
    });
    let prompts = [[3u32, 7, 11, 15, 2, 9], [1, 4, 8, 12, 16, 20], [5, 10, 15, 20, 25, 30]];
    let mut flips = 0usize;
    let mut max_abl_diff = 0.0f32;
    for p in &prompts {
        let b = model.forward(p, None).unwrap();
        let a = model.forward_with_hooks(p, None, Some(&abl_ctx), None).unwrap();
        let b_last = &b.data()[last_off..last_off + v];
        let a_last = &a.data()[last_off..last_off + v];
        let (d, _) = metrics(b_last, a_last);
        max_abl_diff = max_abl_diff.max(d);
        if argmax(b_last) != argmax(a_last) {
            flips += 1;
        }
    }
    println!("ablate  (L0 AttnHead 0): max_abs={max_abl_diff:.2e} flip_rate={flips}/{}", prompts.len());
}
