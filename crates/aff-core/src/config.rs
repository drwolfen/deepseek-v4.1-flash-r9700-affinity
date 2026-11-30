//! DeepSeek-V4 / V4.1 / DSpark / Engram `ModelConfig` serde JSON parser.

use crate::ops::AttnConfig;
use serde::Deserialize;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreFunc {
    Sigmoid,
    Softmax,
    SqrtSoftplus,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Validation(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_shared_expert: u32,
    pub moe_inter: u32,
    pub vocab: u32,
    pub sliding: u32,
    pub index_topk: u32,
    pub n_hash_layer: u32,
    pub q_lora_rank: u32,
    pub o_lora_rank: u32,
    pub hc_mult: u32,
    pub hc_sinkhorn_iters: u32,
    pub index_head_dim: u32,
    pub index_n_heads: u32,
    pub rope_factor: f32,
    pub rope_orig_ctx: u32,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub hc_eps: f32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub routed_scaling: f32,
    pub swiglu_limit: f32,
    pub norm_topk_prob: bool,
    pub compress_ratios: Vec<i32>,

    // DSpark speculative draft
    pub dspark_block: u32,
    pub dspark_noise_token: u32,
    pub dspark_markov_rank: u32,
    pub dspark_taps: Vec<i32>,

    // DeepSeek-V4.1
    pub v41: bool,
    pub o_groups: u32,
    pub kv_source_layers: Vec<i32>,
    pub index_source_layers: Vec<i32>,
    pub candidate_source_layer: i32,
    pub candidate_topk_blocks: u32,
    pub candidate_block: u32,
    pub engram_layers: Vec<i32>,
    pub engram_rows: Vec<u64>,
    pub engram_max_ngram: u32,
    pub engram_vocab: u32,
    pub engram_n_heads: u32,
    pub engram_head_dim: u32,
    pub engram_pad_token: u32,
    pub engram_compressed_vocab: u32,
    pub score_func: ScoreFunc,
    pub gate_temp: f32,
    pub dspark_n_expert: u32,
    pub dspark_n_expert_used: u32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            n_layer: 43,
            n_embd: 4096,
            n_head: 64,
            head_dim: 512,
            rope_dim: 64,
            n_expert: 256,
            n_expert_used: 6,
            n_shared_expert: 1,
            moe_inter: 2048,
            vocab: 129280,
            sliding: 128,
            index_topk: 512,
            n_hash_layer: 3,
            q_lora_rank: 1024,
            o_lora_rank: 1024,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            index_head_dim: 128,
            index_n_heads: 64,
            rope_factor: 16.0,
            rope_orig_ctx: 65536,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            hc_eps: 1e-6,
            rms_eps: 1e-6,
            rope_theta: 10000.0,
            compress_rope_theta: 160000.0,
            routed_scaling: 1.5,
            swiglu_limit: 10.0,
            norm_topk_prob: true,
            compress_ratios: Vec::new(),

            dspark_block: 0,
            dspark_noise_token: 0,
            dspark_markov_rank: 256,
            dspark_taps: Vec::new(),

            v41: false,
            o_groups: 8,
            kv_source_layers: Vec::new(),
            index_source_layers: Vec::new(),
            candidate_source_layer: -1,
            candidate_topk_blocks: 0,
            candidate_block: 0,
            engram_layers: Vec::new(),
            engram_rows: Vec::new(),
            engram_max_ngram: 0,
            engram_vocab: 0,
            engram_n_heads: 0,
            engram_head_dim: 0,
            engram_pad_token: 2,
            engram_compressed_vocab: 0,
            score_func: ScoreFunc::Sigmoid,
            gate_temp: 1.0,
            dspark_n_expert: 0,
            dspark_n_expert_used: 0,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RopeScalingRaw {
    factor: Option<f32>,
    original_max_position_embeddings: Option<u32>,
    beta_fast: Option<f32>,
    beta_slow: Option<f32>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawSection {
    model_type: Option<String>,
    num_hidden_layers: Option<u32>,
    hidden_size: Option<u32>,
    num_attention_heads: Option<u32>,
    head_dim: Option<u32>,
    qk_rope_head_dim: Option<u32>,
    n_routed_experts: Option<u32>,
    num_experts_per_tok: Option<u32>,
    n_shared_experts: Option<u32>,
    moe_intermediate_size: Option<u32>,
    vocab_size: Option<u32>,
    sliding_window: Option<u32>,
    index_topk: Option<u32>,
    num_hash_layers: Option<u32>,
    q_lora_rank: Option<u32>,
    o_lora_rank: Option<u32>,
    hc_mult: Option<u32>,
    index_head_dim: Option<u32>,
    index_n_heads: Option<u32>,
    rope_scaling: Option<RopeScalingRaw>,
    factor: Option<f32>,
    original_max_position_embeddings: Option<u32>,
    beta_fast: Option<f32>,
    beta_slow: Option<f32>,
    hc_sinkhorn_iters: Option<u32>,
    hc_eps: Option<f32>,
    rms_norm_eps: Option<f32>,
    rope_theta: Option<f32>,
    compress_rope_theta: Option<f32>,
    routed_scaling_factor: Option<f32>,
    swiglu_limit: Option<f32>,
    norm_topk_prob: Option<bool>,
    compress_ratios: Option<Vec<i32>>,

    dspark_block_size: Option<u32>,
    dspark_noise_token_id: Option<u32>,
    dspark_markov_rank: Option<u32>,
    dspark_target_layer_ids: Option<Vec<i32>>,

    o_groups: Option<u32>,
    kv_source_layer_ids: Option<Vec<i32>>,
    index_source_layer_ids: Option<Vec<i32>>,
    candidate_source_layer_id: Option<i32>,
    candidate_topk_blocks: Option<u32>,
    candidate_block_size: Option<u32>,
    engram_layer_ids: Option<Vec<i32>>,
    engram_num_embeddings: Option<Vec<u64>>,
    engram_max_ngram_size: Option<u32>,
    engram_vocab_size: Option<u32>,
    engram_n_heads: Option<u32>,
    engram_head_dim: Option<u32>,
    engram_pad_token_id: Option<u32>,
    engram_compressed_vocab_size: Option<u32>,
    gate_temp: Option<f32>,
    dspark_n_routed_experts: Option<u32>,
    dspark_num_experts_per_tok: Option<u32>,
    scoring_func: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct RawRoot {
    #[serde(flatten)]
    top: RawSection,
    text_config: Option<RawSection>,
}

macro_rules! pick {
    ($dst:expr, $t:expr, $r:expr, $field:ident) => {
        if let Some(v) = $t.and_then(|s| s.$field.clone()).or_else(|| $r.$field.clone()) {
            $dst = v;
        }
    };
}

impl ModelConfig {
    pub fn from_json(json: &str) -> Result<Self, ConfigError> {
        let root: RawRoot = serde_json::from_str(json)?;
        let tc = root.text_config.as_ref();
        let top = &root.top;

        let mut c = Self::default();
        // Match `config.cpp`: `model_type` starting with `deepseek_v41` or JSON literal `"deepseek_v41`.
        c.v41 = top
            .model_type
            .as_deref()
            .is_some_and(|m| m.starts_with("deepseek_v41"))
            || tc
                .and_then(|t| t.model_type.as_deref())
                .is_some_and(|m| m.starts_with("deepseek_v41"))
            || json.contains("\"deepseek_v41");

        // Zero defaults when parsing from JSON unless specified, matching `config.cpp` validation
        // for `num_hidden_layers` and `hidden_size` if missing from both config and defaults:
        // Wait: in C++ `ModelConfig` starts with struct initialisers (43, 4096) and overwrites present keys,
        // and only fails if `n_layer == 0 || n_embd == 0`. Preserve that exact behavior!
        pick!(c.n_layer, tc, top, num_hidden_layers);
        pick!(c.n_embd, tc, top, hidden_size);
        pick!(c.n_head, tc, top, num_attention_heads);
        pick!(c.head_dim, tc, top, head_dim);
        pick!(c.rope_dim, tc, top, qk_rope_head_dim);
        pick!(c.n_expert, tc, top, n_routed_experts);
        pick!(c.n_expert_used, tc, top, num_experts_per_tok);
        pick!(c.n_shared_expert, tc, top, n_shared_experts);
        pick!(c.moe_inter, tc, top, moe_intermediate_size);
        pick!(c.vocab, tc, top, vocab_size);
        pick!(c.sliding, tc, top, sliding_window);
        pick!(c.index_topk, tc, top, index_topk);
        pick!(c.q_lora_rank, tc, top, q_lora_rank);
        pick!(c.o_lora_rank, tc, top, o_lora_rank);
        pick!(c.hc_mult, tc, top, hc_mult);
        pick!(c.index_head_dim, tc, top, index_head_dim);
        pick!(c.index_n_heads, tc, top, index_n_heads);

        if let Some(v) = tc
            .and_then(|s| s.num_hash_layers)
            .or(top.num_hash_layers)
        {
            c.n_hash_layer = v;
        } else if c.v41 {
            c.n_hash_layer = 0;
        }

        let rs = tc
            .and_then(|s| s.rope_scaling.as_ref())
            .or(top.rope_scaling.as_ref());
        if let Some(v) = rs
            .and_then(|r| r.factor)
            .or_else(|| tc.and_then(|s| s.factor))
            .or(top.factor)
        {
            c.rope_factor = v;
        }
        if let Some(v) = rs
            .and_then(|r| r.original_max_position_embeddings)
            .or_else(|| tc.and_then(|s| s.original_max_position_embeddings))
            .or(top.original_max_position_embeddings)
        {
            c.rope_orig_ctx = v;
        }
        if let Some(v) = rs
            .and_then(|r| r.beta_fast)
            .or_else(|| tc.and_then(|s| s.beta_fast))
            .or(top.beta_fast)
        {
            c.rope_beta_fast = v;
        }
        if let Some(v) = rs
            .and_then(|r| r.beta_slow)
            .or_else(|| tc.and_then(|s| s.beta_slow))
            .or(top.beta_slow)
        {
            c.rope_beta_slow = v;
        }

        pick!(c.hc_sinkhorn_iters, tc, top, hc_sinkhorn_iters);
        pick!(c.hc_eps, tc, top, hc_eps);
        pick!(c.rms_eps, tc, top, rms_norm_eps);
        pick!(c.rope_theta, tc, top, rope_theta);
        pick!(c.compress_rope_theta, tc, top, compress_rope_theta);
        pick!(c.routed_scaling, tc, top, routed_scaling_factor);
        pick!(c.swiglu_limit, tc, top, swiglu_limit);
        pick!(c.norm_topk_prob, tc, top, norm_topk_prob);
        pick!(c.compress_ratios, tc, top, compress_ratios);

        pick!(c.dspark_block, tc, top, dspark_block_size);
        pick!(c.dspark_noise_token, tc, top, dspark_noise_token_id);
        pick!(c.dspark_markov_rank, tc, top, dspark_markov_rank);
        pick!(c.dspark_taps, tc, top, dspark_target_layer_ids);
        if !c.dspark_taps.windows(2).all(|w| w[0] <= w[1]) {
            c.dspark_taps.sort_unstable();
        }

        if c.v41 {
            pick!(c.o_groups, tc, top, o_groups);
            pick!(c.kv_source_layers, tc, top, kv_source_layer_ids);
            pick!(c.index_source_layers, tc, top, index_source_layer_ids);
            pick!(c.candidate_source_layer, tc, top, candidate_source_layer_id);
            pick!(c.candidate_topk_blocks, tc, top, candidate_topk_blocks);
            pick!(c.candidate_block, tc, top, candidate_block_size);
            pick!(c.engram_layers, tc, top, engram_layer_ids);
            pick!(c.engram_rows, tc, top, engram_num_embeddings);
            pick!(c.engram_max_ngram, tc, top, engram_max_ngram_size);
            pick!(c.engram_vocab, tc, top, engram_vocab_size);
            pick!(c.engram_n_heads, tc, top, engram_n_heads);
            pick!(c.engram_head_dim, tc, top, engram_head_dim);
            pick!(c.engram_pad_token, tc, top, engram_pad_token_id);
            pick!(
                c.engram_compressed_vocab,
                tc,
                top,
                engram_compressed_vocab_size
            );
            pick!(c.gate_temp, tc, top, gate_temp);
            pick!(c.dspark_n_expert, tc, top, dspark_n_routed_experts);
            pick!(c.dspark_n_expert_used, tc, top, dspark_num_experts_per_tok);
            if let Some(sf) = tc
                .and_then(|s| s.scoring_func.as_deref())
                .or(top.scoring_func.as_deref())
            {
                c.score_func = if sf.starts_with("sqrtsoftplus") {
                    ScoreFunc::SqrtSoftplus
                } else if sf.starts_with("softmax") {
                    ScoreFunc::Softmax
                } else {
                    ScoreFunc::Sigmoid
                };
            }
            if c.kv_source_layers.is_empty() || c.index_source_layers.is_empty() {
                return Err(ConfigError::Validation(
                    "v4.1 config without kv_source_layer_ids / index_source_layer_ids".into(),
                ));
            }
            if c.engram_layers.len() != c.engram_rows.len() {
                return Err(ConfigError::Validation(
                    "engram_layer_ids and engram_num_embeddings disagree in length".into(),
                ));
            }
        }

        if c.n_layer == 0 || c.n_embd == 0 {
            return Err(ConfigError::Validation(
                "config missing num_hidden_layers / hidden_size".into(),
            ));
        }

        Ok(c)
    }

    #[inline]
    pub fn ratio_for(&self, layer: u32) -> u32 {
        self.compress_ratios
            .get(layer as usize)
            .copied()
            .map(|x| x as u32)
            .unwrap_or(0)
    }

    #[inline]
    pub fn uses_hash_routing(&self, layer: u32) -> bool {
        layer < self.n_hash_layer
    }

    #[inline]
    fn in_list(v: &[i32], layer: u32) -> bool {
        v.iter().any(|&x| x as u32 == layer)
    }

    #[inline]
    pub fn is_kv_source(&self, layer: u32) -> bool {
        if self.v41 {
            Self::in_list(&self.kv_source_layers, layer)
        } else {
            self.ratio_for(layer) != 0
        }
    }

    #[inline]
    pub fn is_index_source(&self, layer: u32) -> bool {
        if self.v41 {
            Self::in_list(&self.index_source_layers, layer)
        } else {
            self.ratio_for(layer) == 4
        }
    }

    #[inline]
    pub fn is_engram_layer(&self, layer: u32) -> bool {
        Self::in_list(&self.engram_layers, layer)
    }

    #[inline]
    pub fn attn(&self) -> AttnConfig {
        AttnConfig {
            n_head: self.n_head,
            head_dim: self.head_dim.saturating_sub(self.rope_dim),
            rope_dim: self.rope_dim,
            sliding: self.sliding,
            rope_theta: self.rope_theta,
            scale: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_v41_with_vision_and_unsorted_taps() {
        let json = r#"{
            "model_type": "deepseek_v41",
            "unknown_top_key": [1, 2, 3],
            "text_config": {
                "num_hidden_layers": 60,
                "hidden_size": 4096,
                "num_attention_heads": 64,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "n_routed_experts": 384,
                "num_experts_per_tok": 6,
                "compress_ratios": [0, 1, 2, 1, 2],
                "kv_source_layer_ids": [1, 3],
                "index_source_layer_ids": [1, 2, 3],
                "candidate_source_layer_id": 1,
                "candidate_topk_blocks": 16,
                "candidate_block_size": 32,
                "engram_layer_ids": [2, 10],
                "engram_num_embeddings": [384000000, 384000000],
                "engram_max_ngram_size": 3,
                "engram_vocab_size": 129280,
                "engram_n_heads": 8,
                "engram_head_dim": 128,
                "engram_pad_token_id": 2,
                "engram_compressed_vocab_size": 65536,
                "scoring_func": "sqrtsoftplus",
                "gate_temp": 1.25,
                "dspark_block_size": 5,
                "dspark_noise_token_id": 128000,
                "dspark_markov_rank": 256,
                "dspark_target_layer_ids": [58, 2, 29],
                "dspark_n_routed_experts": 128,
                "dspark_num_experts_per_tok": 3,
                "rope_scaling": {
                    "factor": 32.0,
                    "original_max_position_embeddings": 65536,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0
                }
            },
            "vision_config": {
                "hidden_size": 1152,
                "num_hidden_layers": 27
            }
        }"#;

        let cfg = ModelConfig::from_json(json).unwrap();
        assert!(cfg.v41);
        assert_eq!(cfg.n_layer, 60);
        assert_eq!(cfg.n_embd, 4096);
        assert_eq!(cfg.n_hash_layer, 0);
        assert_eq!(cfg.dspark_taps, vec![2, 29, 58]);
        assert_eq!(cfg.score_func, ScoreFunc::SqrtSoftplus);
        assert_eq!(cfg.engram_rows, vec![384_000_000, 384_000_000]);
        assert!((cfg.rope_factor - 32.0).abs() < 1e-6);
        assert!(cfg.is_kv_source(1));
        assert!(!cfg.is_kv_source(2));
        assert!(cfg.is_index_source(2));
        assert!(cfg.is_engram_layer(10));
        assert!(!cfg.uses_hash_routing(0));
        assert_eq!(cfg.ratio_for(2), 2);
        let a = cfg.attn();
        assert_eq!(a.head_dim, 448);
        assert_eq!(a.rope_dim, 64);
        assert_eq!(a.qk_width(), 512);
    }

    #[test]
    fn parses_v4_flat() {
        let json = r#"{
            "num_hidden_layers": 43,
            "hidden_size": 4096,
            "compress_ratios": [0, 0, 4, 128],
            "extra": "ignored"
        }"#;
        let cfg = ModelConfig::from_json(json).unwrap();
        assert!(!cfg.v41);
        assert_eq!(cfg.n_hash_layer, 3);
        assert!(cfg.uses_hash_routing(2));
        assert!(!cfg.uses_hash_routing(3));
        assert!(!cfg.is_kv_source(0));
        assert!(cfg.is_kv_source(2));
        assert!(cfg.is_kv_source(3));
        assert!(cfg.is_index_source(2));
        assert!(!cfg.is_index_source(3));
    }
}
