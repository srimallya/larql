//! Vindex — the queryable model format.
//!
//! Decompile, browse, edit, and recompile neural networks.
//! This crate owns the complete vindex lifecycle:
//! extract, load, query, mutate, patch, save, compile.

// BLAS provided by larql-compute dependency (no direct blas_src needed)

// ── Module structure ──
pub mod clustering;
pub mod config;
pub mod describe;
pub mod error;
pub mod extract;
pub mod format;
pub mod index;
pub mod mmap_util;
pub mod patch;
pub mod vindexfile;

// ── Re-export dependencies ──
pub use ndarray;
pub use tokenizers;

// ── Re-export essentials at crate root ──

// Config
pub use config::dtype::StorageDtype;
pub use config::types::{
    DownMetaRecord, DownMetaTopK, ExtractLevel, LayerBands, MoeConfig, VindexConfig,
    VindexLayerInfo, VindexModelConfig, VindexSource,
};

// Error
pub use error::VindexError;

// Index
pub use index::core::{
    FeatureMeta, GateIndex, IndexLoadCallbacks, SilentLoadCallbacks, VectorIndex, WalkHit,
    WalkTrace,
};
pub use index::residency::{LayerState, ResidencyManager};
pub use index::router::{RouteResult, RouterIndex};

// Describe
pub use describe::{DescribeEdge, LabelSource};

// Extract
pub use extract::{
    build_vindex, build_vindex_from_vectors, build_vindex_resume, build_vindex_streaming,
    IndexBuildCallbacks, SilentBuildCallbacks,
};

// Format
pub use format::checksums;
pub use format::down_meta;
pub use format::load::{
    load_feature_labels, load_vindex_config, load_vindex_embeddings, load_vindex_tokenizer,
};
// Model loading: use larql_models::{load_model_dir, resolve_model_path, load_gguf} directly
pub use format::huggingface::{
    download_hf_weights, is_hf_path, publish_vindex, resolve_hf_vindex, PublishCallbacks,
    SilentPublishCallbacks,
};
pub use format::weights::{
    load_model_weights, write_model_weights, StreamingWeights, WeightSource,
};

// Patch
pub use patch::core::{PatchOp, PatchedVindex, VindexPatch};
pub use patch::knn_store::{KnnEntry, KnnStore};
pub use patch::refine::{refine_gates, RefineInput, RefineResult, RefinedGate};

// Vindexfile
pub use vindexfile::{
    build_from_vindexfile, parse_vindexfile, Vindexfile, VindexfileDirective, VindexfileStage,
};
