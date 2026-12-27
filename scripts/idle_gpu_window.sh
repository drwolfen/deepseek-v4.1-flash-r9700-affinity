#!/usr/bin/env bash
set -euo pipefail

# Safely wait for an idle GPU window (both :8000 metrics and Hermes gateway idle),
# pause Hermes (ESTOP) and the active heavy systemd user unit, run an exclusive GPU
# test/benchmark command, and always clean up + restore the previous heavy unit.

MAX_WAIT_S=3600
IDLE_S=15
FORCE=0
POLL_S=3
KFD_WAIT_S=45
HEALTH_WAIT_S=420
ESTOP_FILE="/home/ydj/.hermes/ESTOP"
HERMES_BIN="/home/ydj/.local/bin/hermes"

HEAVY_UNITS=(
  "ling32-radiance.service"
  "deepseek-v41-affinity.service"
  "qwen4-radiance.service"
  "qwen38-radiance.service"
  "nemochonk-radiance.service"
)

usage() {
  cat <<'EOF'
Usage: scripts/idle_gpu_window.sh [--max-wait-s 3600] [--idle-s 15] [--force] -- <cmd...>

Options:
  --max-wait-s N   Maximum seconds to wait for an idle window (default: 3600)
  --idle-s N       Continuous idle seconds required before stopping unit (default: 15)
  --force          Manual escape hatch: skip idle wait (never use automatically)
  -h, --help       Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-wait-s)
      MAX_WAIT_S="${2:?--max-wait-s requires a value}"
      shift 2
      ;;
    --idle-s)
      IDLE_S="${2:?--idle-s requires a value}"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "ERROR: missing command after --" >&2
  usage >&2
  exit 2
fi

if ! [[ "$MAX_WAIT_S" =~ ^[0-9]+$ && "$IDLE_S" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --max-wait-s and --idle-s must be non-negative integers" >&2
  exit 2
fi

detect_active_unit() {
  local unit
  for unit in "${HEAVY_UNITS[@]}"; do
    if systemctl --user is-active --quiet "$unit" 2>/dev/null; then
      echo "$unit"
      return 0
    fi
  done
  return 1
}

# Returns 0 if metrics endpoint is unreachable or confirms 0 active/waiting requests.
check_metrics_idle() {
  local body
  if ! body="$(curl -sf --max-time 3 http://127.0.0.1:8000/metrics 2>/dev/null)"; then
    return 0
  fi
  python3 - "$body" <<'PY'
import sys

text = sys.argv[1]
target_keys = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "active_requests",
    "running_requests",
    "waiting_requests",
    "affinity:active_requests",
    "affinity:running_requests",
    "affinity:waiting_requests",
)
totals = {}
for raw in text.splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    for key in target_keys:
        if line.startswith(key):
            rest = line[len(key):]
            if rest and rest[0] not in ("{", " ", "\t"):
                continue
            parts = line.rsplit(None, 1)
            if len(parts) == 2:
                try:
                    val = float(parts[1])
                except ValueError:
                    continue
                totals[key] = totals.get(key, 0.0) + val
            break

busy = {k: v for k, v in totals.items() if v > 0.0}
if busy:
    print("busy metrics: " + ", ".join(f"{k}={v:g}" for k, v in sorted(busy.items())))
    sys.exit(1)
sys.exit(0)
PY
}

# Returns 0 if hermes-gateway logs and state files have no recent active generation/tool-loop activity.
check_hermes_idle() {
  local quiet_s="${HERMES_QUIET_S:-180}"
  if (( IDLE_S > quiet_s )); then
    quiet_s="$IDLE_S"
  fi
  local now f mtime age
  now="$(date +%s)"
  for f in /home/ydj/.hermes/state.db-wal /home/ydj/.hermes/state.db /home/ydj/.hermes/state/rich_sent_index.json; do
    if [[ -e "$f" ]]; then
      mtime="$(stat -c %Y "$f" 2>/dev/null || echo 0)"
      age=$((now - mtime))
      if (( age < quiet_s )); then
        echo "busy hermes state file ($(basename "$f") modified ${age}s ago)"
        return 1
      fi
    fi
  done

  local logs hit
  logs="$(journalctl --user -u hermes-gateway --since "45 seconds ago" --no-pager -o cat 2>/dev/null || true)"
  if [[ -z "$logs" ]]; then
    return 0
  fi
  hit="$(printf '%s\n' "$logs" \
    | grep -viE '(health|GET /health|/v1/models|heartbeat|ping|idle)' \
    | grep -iE '(API call|streaming|Tool call|Executing|chat/completions)' \
    | tail -n 3 || true)"
  if [[ -n "$hit" ]]; then
    echo "busy hermes-gateway: $(printf '%s' "$hit" | tr '\n' ' | ' | cut -c1-180)"
    return 1
  fi
  return 0
}

get_request_success_total() {
  local body
  if ! body="$(curl -sf --max-time 3 http://127.0.0.1:8000/metrics 2>/dev/null)"; then
    echo ""
    return 0
  fi
  python3 - "$body" <<'PY'
import sys
total = 0.0
found = False
for raw in sys.argv[1].splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    if line.startswith("vllm:request_success_total"):
        rest = line[len("vllm:request_success_total"):]
        if rest and rest[0] not in ("{", " ", "\t"):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) == 2:
            try:
                total += float(parts[1])
                found = True
            except ValueError:
                pass
print(f"{total:.0f}" if found else "")
PY
}

wait_kfd_clear() {
  local deadline=$((SECONDS + KFD_WAIT_S))
  local proc_dir="/sys/class/kfd/kfd/proc"
  if [[ ! -d "$proc_dir" ]]; then
    return 0
  fi
  while (( SECONDS < deadline )); do
    local entries
    entries="$(find "$proc_dir" -mindepth 1 -maxdepth 1 2>/dev/null || true)"
    if [[ -z "$entries" ]]; then
      echo "[idle_gpu_window] KFD proc table clear." >&2
      return 0
    fi
    sleep 1
  done
  echo "[idle_gpu_window] WARNING: KFD proc table not empty after ${KFD_WAIT_S}s:" >&2
  ls -la "$proc_dir" >&2 || true
  return 0
}

wait_service_ready() {
  local deadline=$((SECONDS + HEALTH_WAIT_S))
  while (( SECONDS < deadline )); do
    if curl -sf --max-time 2 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
      echo "[idle_gpu_window] Service responded on :8000/v1/models." >&2
      return 0
    fi
    sleep 2
  done
  echo "[idle_gpu_window] WARNING: :8000/v1/models did not become ready within ${HEALTH_WAIT_S}s." >&2
  return 1
}

pause_hermes() {
  if [[ -f "$ESTOP_FILE" ]]; then
    echo "[idle_gpu_window] Hermes ESTOP already engaged; leaving owner as-is." >&2
    return 0
  fi
  echo "[idle_gpu_window] Pausing Hermes Agent (ESTOP)..." >&2
  if [[ -x "$HERMES_BIN" ]] && "$HERMES_BIN" pause --reason "idle_gpu_window running Affinity GPU validation on :8000" >/dev/null 2>&1; then
    WE_PAUSED_HERMES=1
  else
    touch "$ESTOP_FILE"
    WE_PAUSED_HERMES=1
  fi
}

resume_hermes() {
  if (( ! WE_PAUSED_HERMES )); then
    return 0
  fi
  echo "[idle_gpu_window] Resuming Hermes Agent (clearing ESTOP)..." >&2
  if [[ -x "$HERMES_BIN" ]] && "$HERMES_BIN" resume >/dev/null 2>&1; then
    return 0
  fi
  rm -f "$ESTOP_FILE"
}

PREV_UNIT=""
STOPPED_UNIT=0
WE_PAUSED_HERMES=0
CLEANED=0

cleanup() {
  local rc=$?
  if (( CLEANED )); then
    return "$rc"
  fi
  CLEANED=1
  trap - EXIT INT TERM

  set +e
  local pat bench_ctrs
  for pat in '^nemochonk-bench' '^affinity-bench' '^affinity-v618' '^deepseek-affinity-bench'; do
    bench_ctrs="$(docker ps -aq --filter "name=${pat}" 2>/dev/null || true)"
    if [[ -n "$bench_ctrs" ]]; then
      echo "[idle_gpu_window] Removing leftover containers matching ${pat}..." >&2
      # shellcheck disable=SC2086
      docker rm -f $bench_ctrs >/dev/null 2>&1 || true
    fi
  done

  if (( STOPPED_UNIT )); then
    wait_kfd_clear
  fi

  local restored_ok=1
  if [[ -n "$PREV_UNIT" && "$STOPPED_UNIT" -eq 1 ]]; then
    echo "[idle_gpu_window] Restarting $PREV_UNIT..." >&2
    systemctl --user start "$PREV_UNIT" || true
    if ! wait_service_ready; then
      restored_ok=0
    fi
  fi

  if (( WE_PAUSED_HERMES )); then
    if (( restored_ok )); then
      resume_hermes
    else
      echo "[idle_gpu_window] WARNING: :8000 NOT healthy; leaving Hermes ESTOP engaged at $ESTOP_FILE!" >&2
    fi
  fi

  exit "$rc"
}

if PREV_UNIT="$(detect_active_unit)"; then
  echo "[idle_gpu_window] Detected active unit: $PREV_UNIT" >&2
  if (( FORCE )); then
    echo "[idle_gpu_window] WARNING: --force set; skipping idle wait." >&2
  else
    deadline=$((SECONDS + MAX_WAIT_S))
    idle_since=""
    req_total_at_idle=""
    while (( SECONDS < deadline )); do
      m_msg=""
      h_msg=""
      m_ok=0
      h_ok=0
      if m_msg="$(check_metrics_idle)"; then
        m_ok=1
      fi
      if h_msg="$(check_hermes_idle)"; then
        h_ok=1
      fi

      if (( m_ok && h_ok )); then
        cur_req_total="$(get_request_success_total)"
        if [[ -z "$idle_since" ]]; then
          idle_since=$SECONDS
          req_total_at_idle="$cur_req_total"
        elif [[ -n "$req_total_at_idle" && -n "$cur_req_total" && "$cur_req_total" != "$req_total_at_idle" ]]; then
          echo "[idle_gpu_window] Waiting (new request completed during idle hold: ${req_total_at_idle} -> ${cur_req_total})..." >&2
          idle_since=$SECONDS
          req_total_at_idle="$cur_req_total"
          sleep "$POLL_S"
          continue
        fi
        held=$((SECONDS - idle_since))
        if (( held >= IDLE_S )); then
          echo "[idle_gpu_window] GPU idle continuously for ${held}s. Proceeding." >&2
          break
        fi
        echo "[idle_gpu_window] Idle ${held}/${IDLE_S}s..." >&2
      else
        idle_since=""
        req_total_at_idle=""
        reason="${m_msg:-}${m_msg:+; }${h_msg:-}"
        echo "[idle_gpu_window] Waiting (${reason})..." >&2
      fi
      sleep "$POLL_S"
    done

    if [[ -z "$idle_since" ]] || (( SECONDS - idle_since < IDLE_S )); then
      echo "[idle_gpu_window] ERROR: Timed out after ${MAX_WAIT_S}s waiting for idle GPU." >&2
      exit 75
    fi
  fi

  trap cleanup EXIT INT TERM
  pause_hermes
  echo "[idle_gpu_window] Stopping $PREV_UNIT..." >&2
  systemctl --user stop "$PREV_UNIT"
  STOPPED_UNIT=1
  wait_kfd_clear
else
  echo "[idle_gpu_window] No heavy systemd user unit active." >&2
  trap cleanup EXIT INT TERM
fi

echo "[idle_gpu_window] Running: $*" >&2
"$@"
CMD_RC=$?
exit "$CMD_RC"
