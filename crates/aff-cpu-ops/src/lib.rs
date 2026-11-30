pub mod attention_meta;
pub mod expert_kernel;
pub mod matvec;
pub mod ops;

pub use attention_meta::{
    build_indexer_chunk_metadata, indexer_short_seq_skip, slice_indexer_subchunk,
    IndexerChunkMeta, IndexerSubChunkView,
};
pub use expert_kernel::{
    cpu_kernel_variant, cpu_kernel_variant_get, expert_gemv_reference, expert_gemv_scaled,
    expert_gemv_scaled_mt, expert_row_slice, expert_stream_bytes, view_of, ExpertMatrixView,
};
pub use matvec::{
    matvec_bf16, matvec_bf16_grouped_mt, matvec_bf16_mt, matvec_bf16_variant,
    matvec_bf16_variant_get, matvec_dense, matvec_dense_grouped_mt, matvec_dense_mt,
    matvec_fp8, DenseW,
};
pub use ops::{
    compress_pool, fp8_kv_qat, hc_control, hc_expand, hc_reduce, head_rms_norm_inplace,
    indexer_scores, o_fp8_qdq_block32, quantize_bf16_to_w4_g128, rms_norm, rms_norm_noweight,
    rope_tail, route_hash, route_topk, softmax_inplace, sqrtsoftplus, swiglu, top_k_select,
    CompressorConfig, HcControl, IndexerConfig, RouterOut,
};
