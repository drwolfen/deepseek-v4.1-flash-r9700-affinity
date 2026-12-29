#!/bin/bash
# Run the affinity server on two R9700s with DeepSeek-V4.1-Flash v6.19.0.
# Set STORAGE_DIR (root holding both model directories) OR override MODELS_DIR /
# ENGRAM_TABLES_DIR / PCACHE_DIR / TOKENIZER / MODEL_PROFILE with host paths; this script
# mounts those host directories into /data/{aff,fp8,pcache} inside Docker.
set -euo pipefail

STORAGE_DIR=${STORAGE_DIR:-/models}
MODEL_PROFILE=${MODEL_PROFILE:-1214-bf-q2}

case "$MODEL_PROFILE" in
  1214-bf-q2)
    DEFAULT_MODELS_DIR="$STORAGE_DIR/DeepSeek-V4.1-Flash-1214-DERISKED-aff"
    DEFAULT_ENGRAM_DIR="$STORAGE_DIR/LLM-Models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8"
    DEFAULT_MODEL_FILE="model-bf-1214.aff"
    DEFAULT_DSPARK_FILE="model-bf-1214.dspark.aff"
    DEFAULT_ENGRAM_FILE="model-bf-1214.engram"
    DEFAULT_PCACHE_SUBDIR="pcache-bf-1214-q2"
    DEFAULT_PLACEMENT_FILE="placement-bf-1214-q2.affprof"
    DEFAULT_HOST_POOL_MIB=200000
    ;;
  1214-q2)
    DEFAULT_MODELS_DIR="$STORAGE_DIR/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff"
    DEFAULT_ENGRAM_DIR="$STORAGE_DIR/LLM-Models/DeepSeek-V4.1-Flash-1214-UNCENSORED-FP8"
    DEFAULT_MODEL_FILE="model-uc-1214.aff"
    DEFAULT_DSPARK_FILE="model-uc-1214.dspark.aff"
    DEFAULT_ENGRAM_FILE="model-uc-1214.engram"
    DEFAULT_PCACHE_SUBDIR="pcache-1214-q2"
    DEFAULT_PLACEMENT_FILE="placement-1214-q2.affprof"
    DEFAULT_HOST_POOL_MIB=200000
    ;;
  1214-mxfp4mix)
    DEFAULT_MODELS_DIR="$STORAGE_DIR/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff"
    DEFAULT_ENGRAM_DIR="$STORAGE_DIR/LLM-Models/DeepSeek-V4.1-Flash-1214-UNCENSORED-FP8"
    DEFAULT_MODEL_FILE="model-uc-1214-mxfp4mix.aff"
    DEFAULT_DSPARK_FILE="model-uc-1214.dspark.aff"
    DEFAULT_ENGRAM_FILE="model-uc-1214.engram"
    DEFAULT_PCACHE_SUBDIR="pcache-1214-mxfp4mix"
    DEFAULT_PLACEMENT_FILE="placement-1214-mxfp4mix.affprof"
    DEFAULT_HOST_POOL_MIB=240000
    ;;
  1017-mxfp4mix)
    DEFAULT_MODELS_DIR="$STORAGE_DIR/DeepSeek-V4.1-Flash-1017-MoonMath-aff"
    DEFAULT_ENGRAM_DIR="$STORAGE_DIR/LLM-Models/DeepSeek-V4.1-Flash-1017-MoonMath-FP8"
    DEFAULT_MODEL_FILE="model-moonmath-1017-mxfp4mix.aff"
    DEFAULT_DSPARK_FILE="model-moonmath-1017.dspark.aff"
    DEFAULT_ENGRAM_FILE="model-moonmath-1017.engram"
    DEFAULT_PCACHE_SUBDIR="pcache-mxfp4mix"
    DEFAULT_PLACEMENT_FILE="placement-mxfp4mix.affprof"
    DEFAULT_HOST_POOL_MIB=240000
    ;;
  1017-q2)
    DEFAULT_MODELS_DIR="$STORAGE_DIR/DeepSeek-V4.1-Flash-1017-MoonMath-aff"
    DEFAULT_ENGRAM_DIR="$STORAGE_DIR/LLM-Models/DeepSeek-V4.1-Flash-1017-MoonMath-FP8"
    DEFAULT_MODEL_FILE="model-moonmath-1017.aff"
    DEFAULT_DSPARK_FILE="model-moonmath-1017.dspark.aff"
    DEFAULT_ENGRAM_FILE="model-moonmath-1017.engram"
    DEFAULT_PCACHE_SUBDIR="pcache"
    DEFAULT_PLACEMENT_FILE="placement.affprof"
    DEFAULT_HOST_POOL_MIB=200000
    ;;
  *)
    printf 'error: unknown MODEL_PROFILE=%s (expected 1214-bf-q2, 1214-mxfp4mix, 1214-q2, 1017-mxfp4mix, or 1017-q2)\n' "$MODEL_PROFILE" >&2
    exit 1
    ;;
esac

MODELS_DIR=${MODELS_DIR:-${MODELS:-$DEFAULT_MODELS_DIR}}
ENGRAM_TABLES_DIR=${ENGRAM_TABLES_DIR:-${ENGRAM_TABLES:-$DEFAULT_ENGRAM_DIR}}
MODEL_FILE=${MODEL_FILE:-$DEFAULT_MODEL_FILE}
DSPARK_FILE=${DSPARK_FILE:-$DEFAULT_DSPARK_FILE}
ENGRAM_FILE=${ENGRAM_FILE:-$DEFAULT_ENGRAM_FILE}
PLACEMENT_FILE=${PLACEMENT_FILE:-$DEFAULT_PLACEMENT_FILE}
HOST_POOL_MIB=${HOST_POOL_MIB:-$DEFAULT_HOST_POOL_MIB}
IMAGE=${IMAGE:-deepseek-affinity:v6.19.0}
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
PCACHE_DIR=${PCACHE_DIR:-$MODELS_DIR/$DEFAULT_PCACHE_SUBDIR}
PCACHE_DIR=$(remap_models_prefix "$PCACHE_DIR")
TOKENIZER_FILE=${TOKENIZER:-$ENGRAM_TABLES_DIR/tokenizer.json}
TOKENIZER_FILE=$(remap_models_prefix "$TOKENIZER_FILE")

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

[ -d "$MODELS_DIR" ] || die "MODELS_DIR does not exist on host: $MODELS_DIR"
[ -d "$ENGRAM_TABLES_DIR" ] || die "ENGRAM_TABLES_DIR does not exist on host: $ENGRAM_TABLES_DIR"

if [ ! -f "$MODELS_DIR/$MODEL_FILE" ]; then
  if [ -f "$MODELS_DIR/$MODEL_FILE.part-00" ]; then
    die "missing reassembled $MODELS_DIR/$MODEL_FILE; run:
  (cd \"$MODELS_DIR\" && sha256sum -c SHA256SUMS.parts && cat $MODEL_FILE.part-* > $MODEL_FILE)"
  fi
  die "missing required model file on host: $MODELS_DIR/$MODEL_FILE"
fi

for req in "$DSPARK_FILE" "$ENGRAM_FILE"; do
  [ -f "$MODELS_DIR/$req" ] || die "missing required file on host: $MODELS_DIR/$req"
done

missing_fp8=()
[ -f "$TOKENIZER_FILE" ] || missing_fp8+=("$TOKENIZER_FILE")
for shard in model-00047-of-00048.safetensors model-00048-of-00048.safetensors; do
  [ -f "$ENGRAM_TABLES_DIR/$shard" ] || missing_fp8+=("$ENGRAM_TABLES_DIR/$shard")
done
if [ ${#missing_fp8[@]} -gt 0 ]; then
  die "missing required tokenizer/Engram file(s): ${missing_fp8[*]}
Ensure tokenizer.json, model-00047-of-00048.safetensors, and model-00048-of-00048.safetensors
(plus vision shards referenced by model.safetensors.index.json, or vision.safetensors) are in \"$ENGRAM_TABLES_DIR\"."
fi

mkdir -p "$PCACHE_DIR"

DOCKER_ARGS=(
  --rm --name "$NAME"
  --security-opt label=disable
  --security-opt seccomp=unconfined
  --ulimit memlock=-1
  --cap-add SYS_NICE
  --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 992 --ipc=host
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
  -e GPU_MAX_HW_QUEUES=1 \
  -e AFF_OVERLAP_SHEXP=0 \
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
  -e AFF_THINK_SOFT_CLOSE_FRAC=0.70 \
  -e AFF_THINK_MAX_FRAC=0.75 \
  -e AFF_THINK_HESITATION_MAX_NGRAM_REPEAT=3 \
  -e AFF_DRY_SKIP_THINK=1 \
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
    -m "/data/aff/$MODEL_FILE" \
    --tokenizer "$TOKENIZER_CONTAINER" \
    --host 0.0.0.0 --port 8000 \
    --raw-completions \
    --gpu-headroom-mib 192 \
    --dspark on \
    --dspark-model "/data/aff/$DSPARK_FILE" \
    --engram "/data/aff/$ENGRAM_FILE" \
    --engram-tables /data/fp8 \
    --prefix-cache-dir /data/pcache \
    --prefix-cache-gib 64 \
    --persistent-prefix-cache \
    --kv-size 327680 \
    --kv-commit 262144 \
    --host-pool-mib "$HOST_POOL_MIB" --host-pool-reserve-mib 1024 \
    --placement-strategy demand \
    --placement-hysteresis 1.6 --placement-min-gain 3.0 \
    --placement-save "/data/aff/$PLACEMENT_FILE" \
    --prefill-chunk-size 8192 \
    --vram-elastic --vram-segment-mib 512 \
    --default-effort 75 \
    --dry-delta 40 \
    --max-tokens-floor 0
