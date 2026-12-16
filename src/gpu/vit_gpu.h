#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Fixed DeepSeek-V4.1 ViT geometry constants.
#define AFF_VIT_E        1024u
#define AFF_VIT_F        2816u
#define AFF_VIT_HEADS    16u
#define AFF_VIT_HEAD_DIM 64u
#define AFF_VIT_QKV      3072u
#define AFF_VIT_IN_DIM   9216u
#define AFF_VIT_LLM_DIM  5120u
#define AFF_VIT_PATCH_K  588u
#define AFF_VIT_BLOCKS   32u

struct VitGpuBlockWeights {
  const uint16_t* norm1_w;     // [1024] BF16
  const uint16_t* wqkv_w;      // [3072, 1024] BF16
  const uint16_t* wqkv_b;      // [3072] BF16
  const uint16_t* wo_w;        // [1024, 1024] BF16
  const uint16_t* wo_b;        // [1024] BF16
  const uint16_t* norm2_w;     // [1024] BF16
  const uint16_t* mlp_w1_w;    // [5632, 1024] BF16 ([gate 2816 | up 2816])
  const uint16_t* mlp_w2_w;    // [1024, 2816] BF16
};

struct VitGpuWeights {
  const uint16_t* patch_w;     // [1024, 588] BF16
  const uint16_t* patch_b;     // [1024] BF16
  VitGpuBlockWeights blocks[32];
  const uint16_t* post_norm_w; // [1024] BF16
  const uint16_t* align_w1_w;  // [5120, 9216] BF16
  const uint16_t* align_w1_b;  // [5120] BF16
  const uint16_t* align_w2_w;  // [5120, 5120] BF16
  const uint16_t* align_w2_b;  // [5120] BF16
  const uint16_t* image_start; // [5120] BF16
  const uint16_t* image_end;   // [5120] BF16
  const uint16_t* image_nl;    // [5120] BF16
};

// Minimum GPU scratch bytes required by `vit_gpu_forward_bf16` for `(hp, wp)` patch grid.
size_t vit_gpu_min_scratch_bytes(uint32_t hp, uint32_t wp);

// Eagerly initializes per-device streams, events, and pinned host staging (0 permanent VRAM).
bool vit_gpu_warmup(int device_id, char* err, size_t err_cap);

// Runs the full 32-layer DeepSeek-V4.1 ViT + 3x3 pixel unshuffle + aligner + special-token
// packaging on GPU `device_id` using gfx1201 Wave32 BF16 WMMA and online-softmax FlashAttention.
//
// - `pixels_f32`: host `[height * width * 3]` RGB normalized `[-1, 1]`, matching DecodedImage::data.
// - `width`, `height`: positive multiples of 14.
// - `out_f32`: host buffer of size `(1 + ((hp+2)/3)*(((wp+2)/3)+1) + 1) * 5120` floats.
// - `out_ntok`: receives `1 + hd * (wd + 1) + 1`.
// - `gpu_scratch`: optional caller-borrowed GPU buffer of size `>= vit_gpu_min_scratch_bytes(hp, wp)`.
//   When nullptr, temporary scratch is hipMalloc'd and hipFree'd inside the call (zero permanent VRAM).
bool vit_gpu_forward_bf16(int device_id, const VitGpuWeights* w,
                          const float* pixels_f32, uint32_t width, uint32_t height,
                          float* out_f32, uint32_t* out_ntok,
                          void* gpu_scratch, size_t gpu_scratch_bytes,
                          char* err, size_t err_cap);

#ifdef __cplusplus
}
#endif
