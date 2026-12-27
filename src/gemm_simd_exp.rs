//! Experimental portable-SIMD (`std::simd`) GEMM kernel behind `--features simd-exp` (P2-21).
//! Requires nightly Rust (`#![feature(portable_simd)]`). Default stable build is unaffected.

use crate::tensor::{Tensor, TensorError};
use std::simd::prelude::*;

/// Multiply `a` [m, k] by `b` [k, n] using `f32x8` accumulation over `n` (i-p-j order).
pub fn gemm_simd_exp(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    let ashape = a.shape();
    let bshape = b.shape();
    if ashape.len() != 2 || bshape.len() != 2 {
        return Err(TensorError::ShapeMismatch {
            expected: ashape.to_vec(),
            actual: bshape.to_vec(),
        });
    }
    let (m, k) = (ashape[0], ashape[1]);
    let (k2, n) = (bshape[0], bshape[1]);
    if k != k2 {
        return Err(TensorError::ShapeMismatch {
            expected: vec![k],
            actual: vec![k2],
        });
    }

    let ad = a.data();
    let bd = b.data();
    let mut out = vec![0.0f32; m * n];
    const LANES: usize = 8;

    for i in 0..m {
        let out_row = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let av = ad[i * k + p];
            let av_vec = f32x8::splat(av);
            let b_row = &bd[p * n..(p + 1) * n];
            let mut j = 0;
            while j + LANES <= n {
                let bv = f32x8::from_slice(&b_row[j..j + LANES]);
                let ov = f32x8::from_slice(&out_row[j..j + LANES]);
                (ov + av_vec * bv).copy_to_slice(&mut out_row[j..j + LANES]);
                j += LANES;
            }
            while j < n {
                out_row[j] += av * b_row[j];
                j += 1;
            }
        }
    }

    Tensor::from_vec(&[m, n], out)
}
