//! POST /v1/trace — residual stream summaries and memory estimates.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::Json;
use larql_models::ModelArchitecture;
use serde::Deserialize;

use crate::error::ServerError;
use crate::state::{AppState, LoadedModel};

#[derive(Deserialize)]
pub struct TraceRequest {
    pub prompt: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_positions")]
    pub positions: String,
    #[serde(default)]
    pub answer: Option<String>,
    #[serde(default)]
    pub with_attention: bool,
}

fn default_mode() -> String {
    "walk".into()
}
fn default_positions() -> String {
    "last".into()
}

fn session_id(headers: &HeaderMap) -> Option<String> {
    headers
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

fn parse_positions(
    spec: &str,
    token_count: usize,
) -> Result<larql_inference::TracePositions, ServerError> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "last" => Ok(larql_inference::TracePositions::Last),
        "all" => Ok(larql_inference::TracePositions::All),
        other => {
            let indices: Vec<usize> = other
                .split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .filter(|p| *p < token_count)
                .collect();
            if indices.is_empty() {
                Err(ServerError::BadRequest(format!(
                    "invalid positions '{spec}' (expected 'last', 'all', or comma-separated indices)",
                )))
            } else {
                Ok(larql_inference::TracePositions::Positions(indices))
            }
        }
    }
}

fn vec_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn layer_band(model: &LoadedModel, layer: i32) -> &'static str {
    if layer < 0 {
        return "embedding";
    }
    let last = model.config.num_layers.saturating_sub(1);
    let bands = model
        .config
        .layer_bands
        .clone()
        .or_else(|| {
            larql_vindex::LayerBands::for_family(&model.config.family, model.config.num_layers)
        })
        .unwrap_or(larql_vindex::LayerBands {
            syntax: (0, last),
            knowledge: (0, last),
            output: (0, last),
        });
    bands.band_for_layer(layer as usize)
}

fn mean_attention_top_tokens(
    weights: &larql_inference::AttentionWeights,
    token_strs: &[String],
) -> Vec<serde_json::Value> {
    let n_heads = weights.heads.len();
    if n_heads == 0 {
        return Vec::new();
    }
    let seq_len = weights.heads[0].len();
    let mut avg = vec![0.0f32; seq_len];
    for head in &weights.heads {
        for (j, &w) in head.iter().enumerate() {
            avg[j] += w;
        }
    }
    for v in &mut avg {
        *v /= n_heads as f32;
    }
    let mut pairs: Vec<(usize, f32)> = avg.into_iter().enumerate().collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    pairs
        .into_iter()
        .take(4)
        .map(|(index, weight)| {
            serde_json::json!({
                "position": index,
                "token": token_strs.get(index).cloned().unwrap_or_else(|| format!("#{index}")),
                "weight": (weight * 1000.0).round() / 1000.0,
            })
        })
        .collect()
}

fn kv_memory_estimate(
    weights: &larql_models::ModelWeights,
    token_count: usize,
) -> serde_json::Value {
    let mut per_token_bytes = 0usize;
    for layer in 0..weights.num_layers {
        if weights.arch.kv_shared_source_layer(layer).is_some() {
            continue;
        }
        let head_dim = weights.arch.head_dim_for_layer(layer);
        let kv_heads = weights.arch.num_kv_heads_for_layer(layer);
        let k_and_v = if weights.arch.v_shares_k(layer) {
            1usize
        } else {
            2usize
        };
        per_token_bytes += kv_heads * head_dim * k_and_v * 2usize;
    }
    let residual_bytes = weights.hidden_size * std::mem::size_of::<f32>();
    let total_kv = per_token_bytes.saturating_mul(token_count);
    let total_residual = residual_bytes.saturating_mul(token_count);
    let ratio = if residual_bytes == 0 {
        0.0
    } else {
        per_token_bytes as f64 / residual_bytes as f64
    };

    serde_json::json!({
        "kv_bytes_per_token_fp16": per_token_bytes,
        "residual_bytes_per_token_f32": residual_bytes,
        "total_kv_bytes_for_prompt": total_kv,
        "total_residual_bytes_for_prompt": total_residual,
        "kv_to_residual_ratio": (ratio * 100.0).round() / 100.0,
    })
}

fn resolve_answer_token_id(
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    answer: &Option<String>,
) -> Result<Option<u32>, ServerError> {
    let Some(answer) = answer else {
        return Ok(None);
    };
    let encoding = tokenizer
        .encode(answer.as_str(), false)
        .map_err(|e| ServerError::BadRequest(format!("answer tokenize error: {e}")))?;
    let ids = encoding.get_ids();
    if ids.len() != 1 {
        return Err(ServerError::BadRequest(format!(
            "answer '{answer}' maps to {} tokens; provide a single token target",
            ids.len()
        )));
    }
    Ok(ids.first().copied())
}

fn run_trace(
    state: &AppState,
    model: &LoadedModel,
    req: &TraceRequest,
    session_id: Option<&str>,
) -> Result<serde_json::Value, ServerError> {
    if model.infer_disabled {
        return Err(ServerError::InferenceUnavailable(
            "inference disabled (--no-infer)".into(),
        ));
    }
    if !model.config.has_model_weights
        && model.config.extract_level != larql_vindex::ExtractLevel::Inference
        && model.config.extract_level != larql_vindex::ExtractLevel::All
    {
        return Err(ServerError::InferenceUnavailable(
            "vindex does not contain model weights. Rebuild with --include-weights".into(),
        ));
    }

    let weights = model
        .get_or_load_weights()
        .map_err(ServerError::InferenceUnavailable)?;

    let encoding = model
        .tokenizer
        .encode(req.prompt.as_str(), true)
        .map_err(|e| ServerError::BadRequest(format!("tokenize error: {e}")))?;
    let token_ids: Vec<u32> = encoding.get_ids().to_vec();
    if token_ids.is_empty() {
        return Err(ServerError::BadRequest("empty prompt".into()));
    }

    let answer_token_id = resolve_answer_token_id(&model.tokenizer, &req.answer)?;

    let start = std::time::Instant::now();
    let trace = match req.mode.as_str() {
        "dense" => {
            let ffn = larql_inference::WeightFfn { weights };
            let positions = parse_positions(&req.positions, token_ids.len())?;
            larql_inference::trace_residuals(
                weights,
                &token_ids,
                positions,
                req.with_attention,
                &ffn,
            )
        }
        "walk" => {
            if let Some(sid) = session_id {
                let sessions = state.sessions.sessions_blocking_write();
                if let Some(session) = sessions.get(sid) {
                    let walk_ffn = larql_inference::WalkFfn::new(weights, &session.patched, 8092);
                    let positions = parse_positions(&req.positions, token_ids.len())?;
                    larql_inference::trace_residuals(
                        weights,
                        &token_ids,
                        positions,
                        req.with_attention,
                        &walk_ffn,
                    )
                } else {
                    drop(sessions);
                    let patched = model.patched.blocking_read();
                    let walk_ffn = larql_inference::WalkFfn::new(weights, &*patched, 8092);
                    let positions = parse_positions(&req.positions, token_ids.len())?;
                    larql_inference::trace_residuals(
                        weights,
                        &token_ids,
                        positions,
                        req.with_attention,
                        &walk_ffn,
                    )
                }
            } else {
                let patched = model.patched.blocking_read();
                let walk_ffn = larql_inference::WalkFfn::new(weights, &*patched, 8092);
                let positions = parse_positions(&req.positions, token_ids.len())?;
                larql_inference::trace_residuals(
                    weights,
                    &token_ids,
                    positions,
                    req.with_attention,
                    &walk_ffn,
                )
            }
        }
        other => {
            return Err(ServerError::BadRequest(format!(
                "invalid mode '{other}' (expected 'walk' or 'dense')"
            )));
        }
    };

    let token_strs: Vec<String> = token_ids
        .iter()
        .map(|&id| {
            larql_inference::decode_token(&model.tokenizer, id)
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| format!("#{id}"))
        })
        .collect();

    let last_position_layers: Vec<serde_json::Value> = trace
        .layer_summaries(weights, &model.tokenizer)
        .into_iter()
        .map(|summary| {
            serde_json::json!({
                "layer": summary.layer,
                "band": layer_band(model, summary.layer),
                "residual_norm": (summary.residual_norm * 100.0).round() / 100.0,
                "attn_delta_norm": (summary.attn_delta_norm * 100.0).round() / 100.0,
                "ffn_delta_norm": (summary.ffn_delta_norm * 100.0).round() / 100.0,
                "top1_token": summary.top1_token.trim(),
                "top1_prob": (summary.top1_prob * 10000.0).round() / 10000.0,
            })
        })
        .collect();

    let answer_trajectory: Vec<serde_json::Value> = if let Some(answer_id) = answer_token_id {
        trace
            .answer_trajectory(weights, answer_id)
            .into_iter()
            .map(|waypoint| {
                serde_json::json!({
                    "layer": waypoint.layer,
                    "band": layer_band(model, waypoint.layer),
                    "rank": waypoint.rank,
                    "prob": (waypoint.prob * 10000.0).round() / 10000.0,
                    "attn_logit": (waypoint.attn_logit * 100.0).round() / 100.0,
                    "ffn_logit": (waypoint.ffn_logit * 100.0).round() / 100.0,
                    "residual_norm": (waypoint.residual_norm * 100.0).round() / 100.0,
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let attention: Vec<serde_json::Value> = trace
        .attention
        .iter()
        .map(|(layer, weights)| {
            serde_json::json!({
                "layer": layer,
                "band": layer_band(model, *layer as i32),
                "top_tokens": mean_attention_top_tokens(weights, &token_strs),
            })
        })
        .collect();

    let positions_all: Vec<serde_json::Value> =
        if req.positions.eq_ignore_ascii_case("all") {
            (0..token_ids.len())
                .map(|position| {
                    let layers: Vec<serde_json::Value> = (-1..weights.num_layers as i32)
                    .filter_map(|layer| trace.node(layer, position))
                    .map(|node| serde_json::json!({
                        "layer": node.layer,
                        "band": layer_band(model, node.layer),
                        "residual_norm": (vec_norm(&node.residual) * 100.0).round() / 100.0,
                        "attn_delta_norm": (vec_norm(&node.attn_delta) * 100.0).round() / 100.0,
                        "ffn_delta_norm": (vec_norm(&node.ffn_delta) * 100.0).round() / 100.0,
                    }))
                    .collect();
                    serde_json::json!({
                        "position": position,
                        "token_id": token_ids[position],
                        "token": token_strs[position],
                        "layers": layers,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(serde_json::json!({
        "prompt": req.prompt.as_str(),
        "mode": req.mode.as_str(),
        "positions": req.positions.as_str(),
        "token_count": token_ids.len(),
        "hidden_size": weights.hidden_size,
        "tokens": token_ids.iter().enumerate().map(|(index, id)| serde_json::json!({
            "position": index,
            "token_id": id,
            "token": token_strs[index],
        })).collect::<Vec<_>>(),
        "layers": last_position_layers,
        "answer": req.answer.as_deref(),
        "answer_trajectory": answer_trajectory,
        "attention": attention,
        "position_heatmap": positions_all,
        "memory_estimate": kv_memory_estimate(weights, token_ids.len()),
        "latency_ms": (latency_ms * 10.0).round() / 10.0,
    }))
}

pub async fn handle_trace(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<TraceRequest>,
) -> Result<Json<serde_json::Value>, ServerError> {
    state.bump_requests();
    let model = state
        .model(None)
        .ok_or_else(|| ServerError::NotFound("no model loaded".into()))?;
    let model = Arc::clone(model);
    let sid = session_id(&headers);
    let state2 = Arc::clone(&state);
    let result =
        tokio::task::spawn_blocking(move || run_trace(&state2, &model, &req, sid.as_deref()))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))??;
    Ok(Json(result))
}

pub async fn handle_trace_multi(
    State(state): State<Arc<AppState>>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
    Json(req): Json<TraceRequest>,
) -> Result<Json<serde_json::Value>, ServerError> {
    state.bump_requests();
    let model = state
        .model(Some(&model_id))
        .ok_or_else(|| ServerError::NotFound(format!("model '{}' not found", model_id)))?;
    let model = Arc::clone(model);
    let sid = session_id(&headers);
    let state2 = Arc::clone(&state);
    let result =
        tokio::task::spawn_blocking(move || run_trace(&state2, &model, &req, sid.as_deref()))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))??;
    Ok(Json(result))
}
