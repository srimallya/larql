//! GET /v1/stats

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::Json;

use crate::error::ServerError;
use crate::state::{AppState, LoadedModel};

fn is_global_layer(cfg: &larql_vindex::VindexModelConfig, layer: usize) -> bool {
    if let Some(layer_types) = &cfg.layer_types {
        return layer_types
            .get(layer)
            .map(|ty| ty.contains("full"))
            .unwrap_or(false);
    }
    if let Some(pattern) = cfg.sliding_window_pattern {
        if pattern == 0 {
            return true;
        }
        return (layer + 1) % pattern == 0;
    }
    false
}

fn memory_estimate(config: &larql_vindex::VindexConfig) -> Option<serde_json::Value> {
    let model_cfg = config.model_config.as_ref()?;
    let mut kv_bytes_per_token = 0usize;
    for layer in 0..config.num_layers {
        let is_global = is_global_layer(model_cfg, layer);
        let head_dim = if is_global {
            model_cfg.global_head_dim.unwrap_or(model_cfg.head_dim)
        } else {
            model_cfg.head_dim
        };
        let kv_heads = if is_global {
            model_cfg
                .num_global_kv_heads
                .unwrap_or(model_cfg.num_kv_heads)
        } else {
            model_cfg.num_kv_heads
        };
        let k_and_v = if model_cfg.attention_k_eq_v {
            1usize
        } else {
            2usize
        };
        kv_bytes_per_token += kv_heads * head_dim * k_and_v * 2usize;
    }
    let residual_bytes_per_token = config.hidden_size * std::mem::size_of::<f32>();
    let ratio = if residual_bytes_per_token == 0 {
        0.0
    } else {
        kv_bytes_per_token as f64 / residual_bytes_per_token as f64
    };

    Some(serde_json::json!({
        "kv_bytes_per_token_fp16": kv_bytes_per_token,
        "residual_bytes_per_token_f32": residual_bytes_per_token,
        "kv_to_residual_ratio": (ratio * 100.0).round() / 100.0,
    }))
}

fn build_stats(model: &LoadedModel) -> serde_json::Value {
    let config = &model.config;
    let total_features: usize = config.layers.iter().map(|l| l.num_features).sum();
    let features_per_layer = if !config.layers.is_empty() {
        config.layers[0].num_features
    } else {
        0
    };

    let layer_bands = config.layer_bands.as_ref().map(|b| {
        serde_json::json!({
            "syntax": [b.syntax.0, b.syntax.1],
            "knowledge": [b.knowledge.0, b.knowledge.1],
            "output": [b.output.0, b.output.1],
        })
    });

    let has_inference = config.extract_level == larql_vindex::ExtractLevel::Inference
        || config.extract_level == larql_vindex::ExtractLevel::All
        || config.has_model_weights;

    let attention = config.model_config.as_ref().map(|cfg| {
        serde_json::json!({
            "head_dim": cfg.head_dim,
            "num_q_heads": cfg.num_q_heads,
            "num_kv_heads": cfg.num_kv_heads,
            "sliding_window": cfg.sliding_window,
            "global_head_dim": cfg.global_head_dim,
            "num_global_kv_heads": cfg.num_global_kv_heads,
            "sliding_window_pattern": cfg.sliding_window_pattern,
        })
    });

    serde_json::json!({
        "model": config.model,
        "family": config.family,
        "layers": config.num_layers,
        "features": total_features,
        "features_per_layer": features_per_layer,
        "hidden_size": config.hidden_size,
        "vocab_size": config.vocab_size,
        "extract_level": config.extract_level.to_string(),
        "dtype": config.dtype.to_string(),
        "layer_bands": layer_bands,
        "attention": attention,
        "memory_estimate": memory_estimate(config),
        "loaded": {
            "browse": true,
            "inference": has_inference && !model.infer_disabled,
        },
    })
}

pub async fn handle_stats(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, ServerError> {
    state.bump_requests();
    let model = state
        .model(None)
        .ok_or_else(|| ServerError::NotFound("no model loaded".into()))?;
    Ok(Json(build_stats(model)))
}

pub async fn handle_stats_multi(
    State(state): State<Arc<AppState>>,
    Path(model_id): Path<String>,
) -> Result<Json<serde_json::Value>, ServerError> {
    state.bump_requests();
    let model = state
        .model(Some(&model_id))
        .ok_or_else(|| ServerError::NotFound(format!("model '{}' not found", model_id)))?;
    Ok(Json(build_stats(model)))
}
