#![deny(unsafe_code)]
#![cfg_attr(feature = "simd-exp", feature(portable_simd))]

//! SandyRust: standalone pure-Rust decoder-only transformer (specv3.md).
pub mod adapter;
#[allow(unsafe_code)]
pub mod arena;
#[cfg(feature = "simd-exp")]
pub mod gemm_simd_exp;
pub mod attention;
pub mod autodiff;
pub mod bpe;
pub mod cache;
pub mod checkpoint;
pub mod config;
pub mod data;
pub mod embedding;
pub mod eval;
pub mod gates;
pub mod gemm;
pub mod generation;
pub mod hooks;
pub mod import;
pub mod loss;
pub mod memory;
pub mod model;
pub mod optimizer;
pub mod paged_kv;
pub mod precision;
pub mod rng;
pub mod sha256;
pub mod tensor;
pub mod tokenizer;
