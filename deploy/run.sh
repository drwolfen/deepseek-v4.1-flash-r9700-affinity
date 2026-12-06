#!/bin/bash
# Run the affinity server on two R9700s with DeepSeek-V4.1-Flash v6.10.0.
# Set STORAGE_DIR (root holding both model directories) OR override MODELS_DIR /
# ENGRAM_TABLES_DIR / PCACHE_DIR / TOKENIZER with host paths; this script mounts
# those host directories into /data/{aff,fp8,pcache} inside Docker.
set -euo pipefail

STORAGE_DIR=${STORAGE_DIR:-/models}
MODELS_DIR=${MODELS_DIR:-${MODELS:-$STORAGE_DIR/DeepSeek-V4.1-Flash-1017-MoonMath-aff}}
ENGRAM_TABLES_DIR=${ENGRAM_TABLES_DIR:-${ENGRAM_TABLES:-$STORAGE_DIR/LLM-Models/DeepSeek-V4.1-Flash-1017-MoonMath-FP8}}
IMAGE=${IMAGE:-deepseek-affinity:v6.10.0}
NAME=${NAME:-deepseek-affinity}
CPUSET_CPUS=${CPUSET_CPUS:-}

remap_models_prefix() {
  local p=$1
  if [ ! -e "$p" ] && [ "${p#/models/}" != "$p" ] && [ -e "$STORAGE_DIR/${p#/models/}" ]; then
    p="$STORAGE_DIR/${p#/models/}"
  fi
  printf '%s' "$p"
}

MODELS_DIR=$(remap_models_prefix "$MODELS_DIR")
ENGRAM_TABLES_DIR=$(remap_models_prefix "$ENGRAM_TABLES_DIR")
PCACHE_DIR=${PCACHE_DIR:-$MODELS_DIR/pcache}
PCACHE_DIR=$(remap_models_prefix "$PCACHE_DIR")
TOKENIZER_FILE=${TOKENIZER:-$ENGRAM_TABLES_DIR/tokenizer.json}
TOKENIZER_FILE=$(remap_models_prefix "$TOKENIZER_FILE")

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

[ -d "$MODELS_DIR" ] || die "MODELS_DIR does not exist on host: $MODELS_DIR"
[ -d "$ENGRAM_TABLES_DIR" ] || die "ENGRAM_TABLES_DIR does not exist on host: $ENGRAM_TABLES_DIR"

if [ ! -f "$MODELS_DIR/model-moonmath-1017.aff" ]; then
  if [ -f "$MODELS_DIR/model-moonmath-1017.aff.part-00" ]; then
    die "missing reassembled $MODELS_DIR/model-moonmath-1017.aff; run:
  (cd \"$MODELS_DIR\" && sha256sum -c SHA256SUMS.parts && cat model-moonmath-1017.aff.part-* > model-moonmath-1017.aff)"
  fi
  die "missing required model file on host: $MODELS_DIR/model-moonmath-1017.aff"
fi

for req in model-moonmath-1017.dspark.aff model-moonmath-1017.engram; do
  [ -f "$MODELS_DIR/$req" ] || die "missing required file on host: $MODELS_DIR/$req"
done

missing_fp8=()
[ -f "$TOKENIZER_FILE" ] || missing_fp8+=("$TOKENIZER_FILE")
for shard in model-00047-of-00048.safetensors model-00048-of-00048.safetensors; do
  [ -f "$ENGRAM_TABLES_DIR/$shard" ] || missing_fp8+=("$ENGRAM_TABLES_DIR/$shard")
done
if [ ${#missing_fp8[@]} -gt 0 ]; then
  die "missing required tokenizer/Engram file(s): ${missing_fp8[*]}
Download them into \"$ENGRAM_TABLES_DIR\" via:
  hf download MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored \\
    tokenizer.json \\
    model-00047-of-00048.safetensors \\
    model-00048-of-00048.safetensors \\
    model-00001-of-00048.safetensors \\
    model-00002-of-00048.safetensors \\
    --local-dir \"$ENGRAM_TABLES_DIR\""
fi

mkdir -p "$PCACHE_DIR"

DOCKER_ARGS=(
  --rm --name "$NAME"
  --security-opt label=disable
  --cap-add SYS_NICE
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host
)
if [ -n "$CPUSET_CPUS" ]; then
  DOCKER_ARGS+=(--cpuset-cpus "$CPUSET_CPUS")
fi

TOKENIZER_CONTAINER=/data/fp8/tokenizer.json
if [ "$(readlink -f "$TOKENIZER_FILE" 2>/dev/null || printf '%s' "$TOKENIZER_FILE")" != "$(readlink -f "$ENGRAM_TABLES_DIR/tokenizer.json" 2>/dev/null || printf '%s' "$ENGRAM_TABLES_DIR/tokenizer.json")" ]; then
  DOCKER_ARGS+=(-v "$TOKENIZER_FILE:/data/tokenizer.json:ro")
  TOKENIZER_CONTAINER=/data/tokenizer.json
fi

exec docker run "${DOCKER_ARGS[@]}" \
  -e AFF_ENGRAM_WARM=1 \
  -e AFF_SPEC_BACKOFF=2 \
  -e AFF_ADAPTIVE_WIDTH=1 \
  -e AFF_BOUNDED_REPLAY=1 \
  -e AFF_FUSE_HC_TAP=1 \
  -e AFF_CACTUS_DELTA=0.35 \
  -e AFF_CACTUS_CAP_R=0.5 \
  -e AFF_CACTUS_ESCAPE=0.25 \
  -e AFF_RESIDENT_BIAS=0.008 \
  -e AFF_MOE_RECON_TILES=32 \
  -e AFF_PREFETCH_RING=0 \
  -e AFF_NOBUDGET_MAX_TOKENS=24576 \
  -e AFF_THINK_REPLY_RESERVE=4096 \
  -e AFF_THINK_LOOP_REPEATS=3 \
  -e AFF_THINK_FREEZE_BREAKER=1 \
  -e AFF_SPARSE_INDEXER=1 \
  -e AFF_INDEXER_SCORE_BUDGET_MB=36 \
  -e AFF_DRAFT_SKIP_MASKED=1 \
  -e AFF_ATTN_LOOKAHEAD=0 \
  -e AFF_PCACHE_DELTA=1 \
  -p 8000:8000 \
  -v "$MODELS_DIR":/data/aff \
  -v "$ENGRAM_TABLES_DIR":/data/fp8 \
  -v "$PCACHE_DIR":/data/pcache \
  "$IMAGE" \
    -m /data/aff/model-moonmath-1017.aff \
    --tokenizer "$TOKENIZER_CONTAINER" \
    --host 0.0.0.0 --port 8000 \
    --raw-completions \
    --gpu-headroom-mib 384 \
    --dspark on \
    --dspark-model /data/aff/model-moonmath-1017.dspark.aff \
    --engram /data/aff/model-moonmath-1017.engram \
    --engram-tables /data/fp8 \
    --prefix-cache-dir /data/pcache \
    --prefix-cache-gib 64 \
    --persistent-prefix-cache \
    --kv-size 327680 \
    --kv-commit 262144 \
    --host-pool-mib 200000 --host-pool-reserve-mib 1024 \
    --placement-strategy demand \
    --placement-hysteresis 1.6 --placement-min-gain 3.0 \
    --placement-save /data/aff/placement.affprof \
    --prefill-chunk-size 8192 \
    --vram-elastic --vram-segment-mib 512 \
    --default-effort 75 \
    --repeat-penalty 1.1 \
    --repeat-last-n 96 \
    --dry-delta 40 \
    --max-tokens-floor 0
