use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::Args;
use larql_inference::{
    trace_residuals, BoundaryWriter, ContextTier, ContextWriter, InferenceModel, TracePositions,
    WeightFfn,
};
use serde::Serialize;

#[derive(Args)]
pub struct ContextBenchArgs {
    /// Model path or HuggingFace model ID.
    model: String,

    /// Large corpus text file to segment into windows.
    #[arg(long)]
    corpus: PathBuf,

    /// Output JSON report path.
    #[arg(short, long)]
    output: PathBuf,

    /// Tokens per corpus window.
    #[arg(long, default_value = "512")]
    window_tokens: usize,

    /// Store the residual at this layer as the boundary/base state.
    #[arg(long, default_value = "22")]
    cutoff_layer: usize,

    /// Final layer to reconstruct/retrieve against. Defaults to the last model layer.
    #[arg(long)]
    final_layer: Option<usize>,

    /// Limit the number of windows processed. Useful for smoke tests.
    #[arg(long)]
    max_windows: Option<usize>,

    /// Number of lexical keywords per window query.
    #[arg(long, default_value = "6")]
    query_keywords: usize,

    /// Retrieval hit@K.
    #[arg(long, default_value = "5")]
    top_k: usize,

    /// Skip the lexical retrieval benchmark and only build checkpoints.
    #[arg(long)]
    no_retrieval: bool,

    /// Optional `.bndx` output path for boundary residuals at `cutoff_layer`.
    #[arg(long)]
    save_boundary: Option<PathBuf>,

    /// Optional `.ctxt` output path for selected critical-layer deltas.
    #[arg(long)]
    save_context: Option<PathBuf>,

    /// Context tier when `--save-context` is set: residual, ffn, or full.
    #[arg(long, default_value = "full")]
    context_tier: String,

    /// Critical layers for the saved context store, e.g. `23-30` or `23,26,29,32`.
    /// Defaults to `cutoff_layer+1..=min(final_layer, cutoff_layer+4)`.
    #[arg(long)]
    critical_layers: Option<String>,
}

#[derive(Serialize)]
struct RetrievalMetrics {
    hit_at_1: f32,
    hit_at_k: f32,
    mean_rank: f32,
}

#[derive(Serialize)]
struct WindowReport {
    window_index: usize,
    token_start: usize,
    token_end: usize,
    token_count: usize,
    snippet: String,
    keyword_query: String,
    reconstruction_l2: f32,
    final_rank: Option<usize>,
    boundary_rank: Option<usize>,
    delta_rank: Option<usize>,
}

#[derive(Serialize)]
struct ContextBenchReport {
    model: String,
    corpus: String,
    hidden_size: usize,
    num_layers: usize,
    cutoff_layer: usize,
    final_layer: usize,
    window_tokens: usize,
    num_corpus_tokens: usize,
    num_windows: usize,
    top_k: usize,
    query_keywords: usize,
    elapsed_seconds: f64,
    save_boundary: Option<String>,
    save_context: Option<String>,
    context_tier: Option<String>,
    critical_layers: Vec<usize>,
    mean_reconstruction_l2: f32,
    max_reconstruction_l2: f32,
    retrieval_final: Option<RetrievalMetrics>,
    retrieval_boundary: Option<RetrievalMetrics>,
    retrieval_delta: Option<RetrievalMetrics>,
    windows: Vec<WindowReport>,
}

struct WindowCheckpoint {
    token_start: usize,
    token_end: usize,
    snippet: String,
    keyword_query: String,
    boundary: Vec<f32>,
    late_delta: Vec<f32>,
    final_residual: Vec<f32>,
    reconstruction_l2: f32,
}

struct RetrievalEval {
    final_rank: usize,
    boundary_rank: usize,
    delta_rank: usize,
}

pub fn run(args: ContextBenchArgs) -> Result<(), Box<dyn std::error::Error>> {
    if args.window_tokens == 0 {
        return Err("window_tokens must be > 0".into());
    }
    if args.query_keywords == 0 {
        return Err("query_keywords must be > 0".into());
    }

    let start = Instant::now();
    eprintln!("Loading model: {}", args.model);
    let model = InferenceModel::load(&args.model)?;
    let weights = model.weights();
    let num_layers = model.num_layers();
    let hidden_size = model.hidden_size();
    let final_layer = args
        .final_layer
        .unwrap_or_else(|| num_layers.saturating_sub(1));

    if args.cutoff_layer >= num_layers {
        return Err(format!(
            "cutoff_layer {} is out of range for model with {} layers",
            args.cutoff_layer, num_layers
        )
        .into());
    }
    if final_layer >= num_layers {
        return Err(format!(
            "final_layer {} is out of range for model with {} layers",
            final_layer, num_layers
        )
        .into());
    }
    if args.cutoff_layer > final_layer {
        return Err("cutoff_layer must be <= final_layer".into());
    }

    let critical_layers = parse_critical_layers(
        args.critical_layers.as_deref(),
        args.cutoff_layer,
        final_layer,
    );
    let context_tier = parse_context_tier(&args.context_tier)?;

    eprintln!("Reading corpus: {}", args.corpus.display());
    let corpus = fs::read_to_string(&args.corpus)?;
    let encoded = model
        .tokenizer()
        .encode(corpus.as_str(), true)
        .map_err(|e| format!("tokenize error: {e}"))?;
    let all_tokens: Vec<u32> = encoded.get_ids().to_vec();

    if all_tokens.is_empty() {
        return Err("corpus tokenized to zero tokens".into());
    }

    let mut window_ranges = Vec::new();
    let mut token_start = 0usize;
    while token_start < all_tokens.len() {
        let token_end = (token_start + args.window_tokens).min(all_tokens.len());
        window_ranges.push((token_start, token_end));
        if let Some(limit) = args.max_windows {
            if window_ranges.len() >= limit {
                break;
            }
        }
        token_start = token_end;
    }

    if window_ranges.is_empty() {
        return Err("no windows selected".into());
    }

    eprintln!(
        "Corpus tokenized to {} tokens across {} windows ({} tokens/window)",
        all_tokens.len(),
        window_ranges.len(),
        args.window_tokens
    );

    let mut snippets = Vec::with_capacity(window_ranges.len());
    for &(start_idx, end_idx) in &window_ranges {
        let decoded = model
            .tokenizer()
            .decode(&all_tokens[start_idx..end_idx], true)
            .unwrap_or_default();
        snippets.push(clean_snippet(&decoded));
    }

    let queries = build_keyword_queries(&snippets, args.query_keywords);

    let mut boundary_writer = match &args.save_boundary {
        Some(path) => Some(BoundaryWriter::create(
            path,
            hidden_size,
            args.window_tokens,
            window_ranges.len(),
        )?),
        None => None,
    };
    let mut context_writer = match &args.save_context {
        Some(path) => Some(ContextWriter::create(
            path,
            hidden_size,
            num_layers,
            args.window_tokens,
            context_tier,
            &critical_layers,
            window_ranges.len(),
        )?),
        None => None,
    };

    let ffn = WeightFfn { weights };
    let mut windows = Vec::with_capacity(window_ranges.len());

    for (window_index, &(start_idx, end_idx)) in window_ranges.iter().enumerate() {
        let token_ids = &all_tokens[start_idx..end_idx];
        let trace = trace_residuals(weights, token_ids, TracePositions::Last, false, &ffn);

        let boundary = trace
            .last_node(args.cutoff_layer as i32)
            .ok_or_else(|| format!("missing cutoff layer {}", args.cutoff_layer))?
            .residual
            .clone();
        let final_residual = trace
            .last_node(final_layer as i32)
            .ok_or_else(|| format!("missing final layer {}", final_layer))?
            .residual
            .clone();

        let mut late_delta = vec![0.0f32; hidden_size];
        for layer in (args.cutoff_layer + 1)..=final_layer {
            let node = trace
                .last_node(layer as i32)
                .ok_or_else(|| format!("missing layer {}", layer))?;
            add_in_place(&mut late_delta, &node.attn_delta);
            add_in_place(&mut late_delta, &node.ffn_delta);
        }

        let reconstruction = add_vectors(&boundary, &late_delta);
        let reconstruction_l2 = l2_distance(&reconstruction, &final_residual);

        if let Some(writer) = boundary_writer.as_mut() {
            writer.append(start_idx, token_ids.len(), &boundary)?;
        }

        if let Some(writer) = context_writer.as_mut() {
            let mut ffn_deltas = Vec::with_capacity(critical_layers.len());
            let mut attn_deltas = Vec::with_capacity(critical_layers.len());
            for &layer in &critical_layers {
                let node = trace
                    .last_node(layer as i32)
                    .ok_or_else(|| format!("missing critical layer {}", layer))?;
                ffn_deltas.push(node.ffn_delta.clone());
                attn_deltas.push(node.attn_delta.clone());
            }
            writer.append(
                start_idx,
                token_ids.len(),
                &boundary,
                &ffn_deltas,
                &attn_deltas,
            )?;
        }

        windows.push(WindowCheckpoint {
            token_start: start_idx,
            token_end: end_idx,
            snippet: snippets[window_index].clone(),
            keyword_query: queries[window_index].clone(),
            boundary,
            late_delta,
            final_residual,
            reconstruction_l2,
        });
    }

    if let Some(writer) = boundary_writer {
        writer.finish()?;
    }
    if let Some(writer) = context_writer {
        writer.finish()?;
    }

    let retrieval = if args.no_retrieval {
        None
    } else {
        Some(run_retrieval_eval(
            &model,
            weights,
            final_layer,
            &windows,
            &ffn,
        )?)
    };

    let mut window_reports = Vec::with_capacity(windows.len());
    for (i, window) in windows.iter().enumerate() {
        let eval = retrieval.as_ref().map(|v| &v[i]);
        window_reports.push(WindowReport {
            window_index: i,
            token_start: window.token_start,
            token_end: window.token_end,
            token_count: window.token_end - window.token_start,
            snippet: window.snippet.clone(),
            keyword_query: window.keyword_query.clone(),
            reconstruction_l2: window.reconstruction_l2,
            final_rank: eval.map(|e| e.final_rank),
            boundary_rank: eval.map(|e| e.boundary_rank),
            delta_rank: eval.map(|e| e.delta_rank),
        });
    }

    let mean_reconstruction_l2 =
        windows.iter().map(|w| w.reconstruction_l2).sum::<f32>() / windows.len() as f32;
    let max_reconstruction_l2 = windows
        .iter()
        .map(|w| w.reconstruction_l2)
        .fold(0.0f32, f32::max);

    let save_boundary = args.save_boundary.as_ref().map(|p| p.display().to_string());
    let save_context = args.save_context.as_ref().map(|p| p.display().to_string());
    let context_tier_name = if args.save_context.is_some() {
        Some(args.context_tier.clone())
    } else {
        None
    };

    let report = ContextBenchReport {
        model: args.model,
        corpus: args.corpus.display().to_string(),
        hidden_size,
        num_layers,
        cutoff_layer: args.cutoff_layer,
        final_layer,
        window_tokens: args.window_tokens,
        num_corpus_tokens: all_tokens.len(),
        num_windows: windows.len(),
        top_k: args.top_k,
        query_keywords: args.query_keywords,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        save_boundary,
        save_context,
        context_tier: context_tier_name,
        critical_layers,
        mean_reconstruction_l2,
        max_reconstruction_l2,
        retrieval_final: retrieval
            .as_ref()
            .map(|r| summarize_ranks(r.iter().map(|e| e.final_rank), args.top_k, windows.len())),
        retrieval_boundary: retrieval
            .as_ref()
            .map(|r| summarize_ranks(r.iter().map(|e| e.boundary_rank), args.top_k, windows.len())),
        retrieval_delta: retrieval
            .as_ref()
            .map(|r| summarize_ranks(r.iter().map(|e| e.delta_rank), args.top_k, windows.len())),
        windows: window_reports,
    };

    fs::write(&args.output, serde_json::to_vec_pretty(&report)?)?;

    eprintln!(
        "Wrote report: {} ({} windows, {:.3}s, mean reconstruction L2 {:.6})",
        args.output.display(),
        report.num_windows,
        report.elapsed_seconds,
        report.mean_reconstruction_l2
    );

    Ok(())
}

fn run_retrieval_eval(
    model: &InferenceModel,
    weights: &larql_inference::ModelWeights,
    final_layer: usize,
    windows: &[WindowCheckpoint],
    ffn: &WeightFfn<'_>,
) -> Result<Vec<RetrievalEval>, Box<dyn std::error::Error>> {
    let mut out = Vec::with_capacity(windows.len());

    for (target, window) in windows.iter().enumerate() {
        let encoding = model
            .tokenizer()
            .encode(window.keyword_query.as_str(), true)
            .map_err(|e| format!("tokenize query error: {e}"))?;
        let query_tokens: Vec<u32> = encoding.get_ids().to_vec();
        if query_tokens.is_empty() {
            out.push(RetrievalEval {
                final_rank: windows.len(),
                boundary_rank: windows.len(),
                delta_rank: windows.len(),
            });
            continue;
        }

        let trace = trace_residuals(weights, &query_tokens, TracePositions::Last, false, ffn);
        let query = trace
            .last_node(final_layer as i32)
            .ok_or_else(|| format!("missing final query layer {}", final_layer))?
            .residual
            .clone();

        out.push(RetrievalEval {
            final_rank: rank_for_target(&query, windows, target, |w| &w.final_residual),
            boundary_rank: rank_for_target(&query, windows, target, |w| &w.boundary),
            delta_rank: rank_for_target(&query, windows, target, |w| &w.late_delta),
        });
    }

    Ok(out)
}

fn rank_for_target<F>(query: &[f32], windows: &[WindowCheckpoint], target: usize, proj: F) -> usize
where
    F: Fn(&WindowCheckpoint) -> &[f32],
{
    let mut scored: Vec<(usize, f32)> = windows
        .iter()
        .enumerate()
        .map(|(i, window)| (i, cosine(query, proj(window))))
        .collect();

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    scored
        .iter()
        .position(|(idx, _)| *idx == target)
        .map(|i| i + 1)
        .unwrap_or(windows.len())
}

fn summarize_ranks<I>(ranks: I, top_k: usize, total: usize) -> RetrievalMetrics
where
    I: Iterator<Item = usize>,
{
    let mut count = 0usize;
    let mut hit1 = 0usize;
    let mut hitk = 0usize;
    let mut rank_sum = 0usize;

    for rank in ranks {
        count += 1;
        rank_sum += rank;
        if rank == 1 {
            hit1 += 1;
        }
        if rank <= top_k {
            hitk += 1;
        }
    }

    let denom = count.max(1) as f32;
    RetrievalMetrics {
        hit_at_1: hit1 as f32 / denom,
        hit_at_k: hitk as f32 / denom,
        mean_rank: rank_sum as f32 / denom.min(total as f32),
    }
}

fn parse_context_tier(raw: &str) -> Result<ContextTier, Box<dyn std::error::Error>> {
    match raw.to_ascii_lowercase().as_str() {
        "residual" | "tier1" | "1" => Ok(ContextTier::Residual),
        "ffn" | "ffn-deltas" | "tier2" | "2" => Ok(ContextTier::FfnDeltas),
        "full" | "tier3" | "3" => Ok(ContextTier::Full),
        _ => Err(format!("invalid context tier: {raw}").into()),
    }
}

fn parse_critical_layers(
    spec: Option<&str>,
    cutoff_layer: usize,
    final_layer: usize,
) -> Vec<usize> {
    let mut layers = if let Some(spec) = spec {
        parse_layer_list(spec)
    } else {
        ((cutoff_layer + 1)..=final_layer.min(cutoff_layer + 4)).collect()
    };

    layers.retain(|&layer| layer > cutoff_layer && layer <= final_layer);
    layers.sort_unstable();
    layers.dedup();
    layers
}

fn parse_layer_list(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            let start = a.trim().parse::<usize>().unwrap_or(0);
            let end = b.trim().parse::<usize>().unwrap_or(0);
            if start <= end {
                out.extend(start..=end);
            }
        } else if let Ok(layer) = part.parse::<usize>() {
            out.push(layer);
        }
    }
    out
}

fn build_keyword_queries(snippets: &[String], query_keywords: usize) -> Vec<String> {
    let documents: Vec<Vec<String>> = snippets.iter().map(|s| words(s)).collect();
    let mut doc_freq: HashMap<String, usize> = HashMap::new();

    for doc in &documents {
        let unique: HashSet<&str> = doc.iter().map(String::as_str).collect();
        for token in unique {
            *doc_freq.entry(token.to_string()).or_insert(0) += 1;
        }
    }

    let total_docs = documents.len().max(1) as f32;
    documents
        .iter()
        .map(|doc| {
            let mut tf: HashMap<&str, usize> = HashMap::new();
            for token in doc {
                *tf.entry(token.as_str()).or_insert(0) += 1;
            }

            let mut scored: Vec<(&str, f32)> = tf
                .iter()
                .map(|(token, count)| {
                    let df = *doc_freq.get(*token).unwrap_or(&1) as f32;
                    let idf = ((total_docs + 1.0) / (df + 1.0)).ln() + 1.0;
                    (*token, *count as f32 * idf)
                })
                .collect();

            scored.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(b.0))
            });

            let mut picked: Vec<&str> = scored
                .iter()
                .take(query_keywords)
                .map(|(token, _)| *token)
                .collect();

            if picked.is_empty() {
                picked.extend(doc.iter().take(query_keywords).map(String::as_str));
            }

            format!("apollo transcript context {}", picked.join(" "))
        })
        .collect()
}

fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '\'' {
            current.push(ch.to_ascii_lowercase());
        } else if !current.is_empty() {
            if keep_word(&current) {
                out.push(current.clone());
            }
            current.clear();
        }
    }

    if !current.is_empty() && keep_word(&current) {
        out.push(current);
    }

    out
}

fn keep_word(word: &str) -> bool {
    if word.len() < 4 {
        return false;
    }

    !matches!(
        word,
        "about"
            | "after"
            | "again"
            | "apollo"
            | "been"
            | "before"
            | "could"
            | "from"
            | "have"
            | "into"
            | "just"
            | "mission"
            | "over"
            | "that"
            | "their"
            | "them"
            | "there"
            | "they"
            | "this"
            | "transcript"
            | "upon"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "with"
            | "would"
            | "your"
    )
}

fn clean_snippet(decoded: &str) -> String {
    decoded
        .split_whitespace()
        .take(40)
        .collect::<Vec<_>>()
        .join(" ")
}

fn add_in_place(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
}

fn add_vectors(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f32>()
        .sqrt()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;

    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }

    if na <= 1e-12 || nb <= 1e-12 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ranges() {
        assert_eq!(
            parse_layer_list("23-25,29,31-32"),
            vec![23, 24, 25, 29, 31, 32]
        );
    }

    #[test]
    fn filters_critical_layers() {
        assert_eq!(
            parse_critical_layers(Some("20-24,26"), 22, 26),
            vec![23, 24, 26]
        );
    }

    #[test]
    fn extracts_keywords() {
        let queries = build_keyword_queries(
            &[
                "eagle has landed on the moon surface".to_string(),
                "houston guidance computer alarm landing radar".to_string(),
            ],
            3,
        );
        assert_eq!(queries.len(), 2);
        assert!(queries[0].contains("eagle") || queries[0].contains("surface"));
        assert!(queries[1].contains("guidance") || queries[1].contains("radar"));
    }
}
