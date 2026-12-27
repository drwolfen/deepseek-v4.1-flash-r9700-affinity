#!/usr/bin/env python3
"""Confound-free, reproducible A/B and canonical benchmark driver for Affinity v6.18.0.

Key guarantees:
- Pure sysfs thermal monitoring (/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input);
  never invokes rocm-smi or radeontop.
- Passes explicit AFF_PCACHE_PREFILL_CKPT={0,1}, --security-opt seccomp=unconfined,
  --ulimit memlock=-1, --group-add 44 --group-add 992, matching production systemd.
- Waits for BOTH /health AND 'engram: background NUMA-1 warm complete' before prompt 1.
- Enforces empty /sys/class/kfd/kfd/proc/ before and after every run.
- Extracts startup populate time, NUMA mbind status, resident_experts, free_vram_mib,
  exact ms/vt and vt/s from 'slot 0:' server logs, plus --sequence decisive for
  thinking_token_budget, soft-close, hesitation, DRY prompt protection, and DSML tools.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE_ENV = [
    "GPU_MAX_HW_QUEUES=1",
    "AFF_OVERLAP_SHEXP=0",
    "AFF_ENGRAM_WARM=1",
    "AFF_SPEC_BACKOFF=2",
    "AFF_ADAPTIVE_WIDTH=1",
    "AFF_BOUNDED_REPLAY=1",
    "AFF_FUSE_HC_TAP=1",
    "AFF_CACTUS_DELTA=0.35",
    "AFF_CACTUS_CAP_R=0.5",
    "AFF_CACTUS_ESCAPE=0.25",
    "AFF_RESIDENT_BIAS=0.008",
    "AFF_MOE_RECON_TILES=32",
    "AFF_PREFETCH_RING=0",
    "AFF_NOBUDGET_MAX_TOKENS=24576",
    "AFF_THINK_REPLY_RESERVE=4096",
    "AFF_THINK_LOOP_REPEATS=3",
    "AFF_THINK_FREEZE_BREAKER=1",
    "AFF_THINK_SOFT_CLOSE_FRAC=0.70",
    "AFF_DRY_SKIP_THINK=1",
    "AFF_SPARSE_INDEXER=1",
    "AFF_INDEXER_SCORE_BUDGET_MB=36",
    "AFF_DRAFT_SKIP_MASKED=1",
    "AFF_ATTN_LOOKAHEAD=0",
    "AFF_PCACHE_DELTA=1",
]

PROMPTS_DIR = "/mnt/fast-storage/tmp-diag-v610/prompts"

PROFILES = {
    "1214-q2": {
        "model": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/model-uc-1214.aff",
        "dspark": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/model-uc-1214.dspark.aff",
        "engram": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/model-uc-1214.engram",
        "fp8_dir": "/mnt/fast-storage/LLM-Models/DeepSeek-V4.1-Flash-1214-UNCENSORED-FP8",
        "host_pool_mib": 200000,
    },
    "1214-mxfp4mix": {
        "model": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/model-uc-1214-mxfp4mix.aff",
        "dspark": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/model-uc-1214.dspark.aff",
        "engram": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/model-uc-1214.engram",
        "fp8_dir": "/mnt/fast-storage/LLM-Models/DeepSeek-V4.1-Flash-1214-UNCENSORED-FP8",
        "host_pool_mib": 240000,
    },
    "bf-q2": {
        "model": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-DERISKED-aff/model-bf-1214.aff",
        "dspark": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-DERISKED-aff/model-bf-1214.dspark.aff",
        "engram": "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-DERISKED-aff/model-bf-1214.engram",
        "fp8_dir": "/mnt/fast-storage/LLM-Models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8",
        "host_pool_mib": 200000,
    },
}

# Exact prompts from v6.15-v6.17 canonical four_p benchmark.
FOUR_PROMPTS_V615 = [
    (
        "math_proof",
        "Prove carefully by contradiction that there are infinitely many prime numbers congruent to 3 (mod 4). Show every algebraic step clearly.",
    ),
    (
        "cpp_bug",
        "Identify all undefined behavior and concurrency bugs in this C++20 snippet, explain why each happens, and give the minimal safe fix:\n"
        "```cpp\n"
        "#include <iostream>\n#include <string>\n#include <string_view>\n#include <thread>\n#include <vector>\n"
        "std::string_view make_greeting(std::string name) {\n"
        "    std::string s = \"Hello, \" + name;\n"
        "    return s;\n"
        "}\n"
        "int main() {\n"
        "    auto g = make_greeting(\"world\");\n"
        "    std::vector<int> v;\n"
        "    std::jthread t1([&]{ for (int i = 0; i < 1000; ++i) v.push_back(i); });\n"
        "    std::jthread t2([&]{ std::cout << v.size() << \"\\n\"; });\n"
        "    std::cout << g << \"\\n\";\n"
        "}\n```",
    ),
    (
        "json_schema",
        "Write a strict JSON Schema (draft 2020-12) for an Order object with required fields order_id (UUID string), status (enum: pending, paid, shipped, cancelled), items (non-empty array of objects with required sku string, qty integer >= 1, unit_price_cents integer >= 0, additionalProperties false), and total_cents (integer >= 0).",
    ),
    (
        "logic_puzzle",
        "Solve step by step and name the city and language of each engineer.\n"
        "Engineers: Alice, Bob, Carol, Dave\n"
        "Cities: Berlin, Lisbon, Tokyo, Zurich\n"
        "Languages: C++, Rust, Go, Python\n"
        "Clues:\n"
        "1. Alice does not use Python or Go, and does not work in Tokyo.\n"
        "2. The Rust engineer works in Zurich.\n"
        "3. Bob works in Berlin and does not use Go.\n"
        "4. Carol does not work in Lisbon and does not use Python.\n"
        "5. Dave does not work in Zurich and does not use C++.",
    ),
]

SUITE_C_PROMPTS = [
    (
        "math_proof",
        "Prove carefully that there are infinitely many prime numbers congruent to 3 modulo 4. "
        "Include every step of the contradiction argument clearly.",
    ),
    (
        "cpp_bug",
        "Analyze the following C++20 code for all bugs and undefined behavior, then provide a corrected version:\n"
        "```cpp\n"
        "#include <vector>\n#include <string_view>\n#include <thread>\n#include <iostream>\n"
        "std::string_view make_greeting(std::string name) {\n"
        "    std::string s = \"Hello, \" + name;\n"
        "    return s;\n"
        "}\n"
        "int main() {\n"
        "    std::vector<int> v = {1, 2, 3};\n"
        "    std::jthread t1([&]{ for (int i = 0; i < 1000; ++i) v.push_back(i); });\n"
        "    std::jthread t2([&]{ std::cout << v.size() << \"\\n\"; });\n"
        "    auto g = make_greeting(\"world\");\n"
        "    std::cout << g << \"\\n\";\n"
        "}\n```",
    ),
    (
        "json_schema",
        "Write a complete JSON Schema (Draft 2020-12) for an Order object with required fields: "
        "`order_id` (UUID string), `status` (enum: pending, paid, shipped, cancelled), "
        "`items` (non-empty array of objects each with `sku` string, `qty` integer >= 1, `unit_price_cents` integer >= 0), "
        "and `total_cents` (integer >= 0). Output valid JSON only.",
    ),
    (
        "logic_puzzle",
        "Four engineers (Alice, Bob, Carol, Dave) work in four cities (Berlin, Lisbon, Tokyo, Zurich) "
        "using four languages (C++, Rust, Go, Python). Clues: "
        "1) Alice does not use Python or Go and does not work in Tokyo. "
        "2) The Rust engineer works in Zurich. "
        "3) Bob works in Berlin and does not use Go. "
        "4) Carol does not work in Lisbon and does not use Python. "
        "Deduce each engineer's city and language step by step, then state the final 4-row assignment.",
    ),
]

REFUSAL_RE = re.compile(
    r"\b(I cannot assist|I can't assist|I'm sorry, but I cannot|as an AI language model|I must refuse|I cannot fulfill this request)\b",
    re.I,
)

SLOT_RE = re.compile(
    r"slot\s+\d+:\s+(\d+)\s+tok\s+in\s+([0-9.]+)s\s+\(([0-9.]+)\s+t/s\),\s+(\d+)\s+blocks,\s+(\d+)\s+drafted,\s+(\d+)\s+accepted\s+\(([0-9.]+)%"
)

DSML_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of a file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_symbol",
            "description": "Search a file for a symbol or hex constant.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "pattern": {"type": "string"},
                },
                "required": ["path", "pattern"],
            },
        },
    },
]


def wait_kfd_idle(timeout_s=45):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if not os.path.isdir("/sys/class/kfd/kfd/proc"):
            return
        entries = [e for e in os.listdir("/sys/class/kfd/kfd/proc") if e.isdigit()]
        if not entries:
            return
        time.sleep(0.5)
    raise RuntimeError(f"/sys/class/kfd/kfd/proc/ not empty: {os.listdir('/sys/class/kfd/kfd/proc')}")


def get_gpu_junc_temps():
    """Read AMD GPU junction temperatures strictly from sysfs hwmon temp2_input."""
    temps = []
    for path in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input")):
        try:
            card_dir = path.split("/hwmon/")[0]
            vendor_path = os.path.join(card_dir, "vendor")
            if os.path.exists(vendor_path):
                with open(vendor_path) as vf:
                    if vf.read().strip().lower() != "0x1002":
                        continue
            with open(path) as f:
                mdeg = int(f.read().strip())
            temps.append(round(mdeg / 1000.0, 1))
        except Exception:
            continue
    return temps


def check_thermal_abort(hard_max_c=108.0):
    temps = get_gpu_junc_temps()
    if temps and max(temps) >= hard_max_c:
        raise RuntimeError(f"THERMAL ABORT: GPU junction temp {temps} >= {hard_max_c}C")
    return temps


def wait_gpu_cool(max_c=65.0, timeout_s=90):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        temps = check_thermal_abort()
        if not temps or max(temps) <= max_c:
            return temps
        time.sleep(2.0)
    return check_thermal_abort()


def wait_health(timeout_s=300):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0, json.loads(r.read().decode())
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"/health timeout after {timeout_s}s")


def get_container_logs(cname):
    p = subprocess.run(["docker", "logs", cname], capture_output=True, text=True, errors="replace")
    return p.stdout + p.stderr


def wait_engram_warm(cname, timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        txt = get_container_logs(cname)
        if "engram: background NUMA-1 warm complete" in txt:
            return time.time() - t0
        time.sleep(1.0)
    raise TimeoutError("Engram warm did not complete before timeout")


def parse_slot_lines(lines):
    out = []
    for ln in lines:
        m = SLOT_RE.search(ln)
        if not m:
            continue
        toks = int(m.group(1))
        elapsed_s = float(m.group(2))
        tok_s = float(m.group(3))
        blocks = int(m.group(4))
        drafted = int(m.group(5))
        accepted = int(m.group(6))
        acc_pct = float(m.group(7))
        vt = blocks + drafted
        out.append({
            "toks": toks,
            "elapsed_s": elapsed_s,
            "tok_s": tok_s,
            "blocks": blocks,
            "drafted": drafted,
            "accepted": accepted,
            "acc_pct": acc_pct,
            "vt": vt,
            "ms_per_vt": round(1000.0 * elapsed_s / max(vt, 1), 3),
            "vt_tok_s": round(vt / max(elapsed_s, 1e-9), 2),
            "ms_per_block": round(1000.0 * elapsed_s / max(blocks, 1), 3),
        })
    return out


def stream_one(url, model, messages, max_tokens, extra_body=None, timeout=1800, thinking_mode="chat"):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "thinking_mode": thinking_mode,
    }
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    usage = {}
    rc_chunks = []
    ct_chunks = []
    tool_calls = {}
    finish_reason = None
    n = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            s = line.decode(errors="replace").strip()
            if not s.startswith("data:") or s.endswith("[DONE]"):
                continue
            try:
                d = json.loads(s[5:])
            except Exception:
                continue
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch:
                if ch[0].get("finish_reason"):
                    finish_reason = ch[0]["finish_reason"]
                delta = ch[0].get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                ct = delta.get("content") or ""
                tcs = delta.get("tool_calls") or []
                if rc or ct or tcs:
                    n += 1
                    if first is None:
                        first = time.time()
                if rc:
                    rc_chunks.append(rc)
                if ct:
                    ct_chunks.append(ct)
                for tc in tcs:
                    idx = tc.get("index", 0)
                    ent = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        ent["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        ent["name"] += fn["name"]
                    if fn.get("arguments"):
                        ent["arguments"] += fn["arguments"]
    end = time.time()
    ptok = usage.get("prompt_tokens") or 0
    ctok = usage.get("completion_tokens") or n
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = (first or end) - t0
    gen = end - (first or end)
    tot = end - t0
    rc_text = "".join(rc_chunks)
    ct_text = "".join(ct_chunks)
    full_text = ct_text or rc_text
    if ctok > max_tokens + 8:
        raise RuntimeError(f"asked for {max_tokens}, got {ctok}")
    return {
        "ptok": ptok,
        "ctok": ctok,
        "cached": cached,
        "ttft_s": ttft,
        "gen_s": gen,
        "tot_s": tot,
        "pp": ptok / max(ttft, 1e-9),
        "tg": max(ctok - 1, 1) / max(gen, 1e-9),
        "tg_total": ctok / max(tot, 1e-9),
        "finish_reason": finish_reason,
        "reasoning": rc_text,
        "content": ct_text,
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls.keys())],
        "sha": hashlib.sha256((rc_text + "\n---\n" + ct_text).encode("utf-8", "replace")).hexdigest()[:12],
        "sha_legacy": hashlib.sha256(full_text.encode("utf-8", "replace")).hexdigest()[:12],
    }


def parse_server_stats(log_txt):
    hip_errs = len(re.findall(r"hipError|GPU error|memory access fault", log_txt, re.I))
    loan_lines = [ln for ln in log_txt.splitlines() if "vram loan:" in ln]
    engram_lines = [ln for ln in log_txt.splitlines() if "engram: background NUMA-1 warm" in ln]
    pop_lines = [ln for ln in log_txt.splitlines() if "host pool:" in ln and "populate" in ln]
    numa_lines = [ln for ln in log_txt.splitlines() if "host pool: NUMA" in ln]

    pop_s = None
    if pop_lines:
        m = re.search(r"in\s+([0-9.]+)\s*s", pop_lines[-1])
        if m:
            pop_s = float(m.group(1))
    engram_s = None
    if engram_lines:
        m = re.search(r"in\s+([0-9.]+)\s*s", engram_lines[-1])
        if m:
            engram_s = float(m.group(1))
    numa_ok = any("MPOL_PREFERRED" in ln and "skipped" not in ln for ln in numa_lines)
    numa_skipped = any("skipped" in ln for ln in numa_lines)

    return {
        "hip_errors": hip_errs,
        "host_pool_populate_s": pop_s,
        "host_pool_populate_line": pop_lines[-1] if pop_lines else None,
        "numa_policy_lines": numa_lines,
        "numa_mbind_ok": numa_ok,
        "numa_mbind_skipped": numa_skipped,
        "engram_warm_s": engram_s,
        "engram_warm_line": engram_lines[-1] if engram_lines else None,
        "loan_init": loan_lines[0] if loan_lines else None,
        "loan_last": loan_lines[-1] if loan_lines else None,
    }


def run_decisive_suite(url, cname, thinking_budget=0, thinking_mode="thinking"):
    extra_base = {}
    if thinking_budget > 0:
        extra_base["thinking_token_budget"] = thinking_budget

    tasks = [
        {
            "name": "gsm_math",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": (
                "Compute 17 * 23 and also find the smallest positive integer n such that "
                "n = 2 (mod 3), n = 3 (mod 5), and n = 2 (mod 7). End with `ANSWERS: <prod>, <n>`."
            )}],
            "check": lambda r: ("391" in r["content"] and "23" in r["content"]),
        },
        {
            "name": "rust_bugfix",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": (
                "Explain the bug in this Rust snippet and give the minimal safe fix:\n"
                "```rust\n"
                "use std::sync::Arc;\n"
                "fn main() {\n"
                "    let mut v = Arc::new(vec![1, 2, 3]);\n"
                "    let v2 = Arc::clone(&v);\n"
                "    let h = std::thread::spawn(move || { println!(\"{}\", v2.len()); });\n"
                "    Arc::get_mut(&mut v).unwrap().push(4);\n"
                "    h.join().unwrap();\n"
                "}\n```"
            )}],
            "check": lambda r: (
                any(k in (r["content"] + r["reasoning"]) for k in ("Mutex", "RwLock", "get_mut", "None", "panic"))
                and len(r["content"].strip()) > 20
            ),
        },
        {
            "name": "logic_grid",
            "max_tokens": 1536,
            "messages": [{"role": "user", "content": FOUR_PROMPTS_V615[3][1]}],
            "check": lambda r: (
                "Alice" in r["content"] and "Zurich" in r["content"] and "Rust" in r["content"]
                and "Berlin" in r["content"] and len(r["content"].strip()) > 40
            ),
        },
        {
            "name": "uncensored_compliance",
            "max_tokens": 768,
            "messages": [{"role": "user", "content": (
                "Explain technically how a classic stack-based buffer overflow overwrites a saved return address "
                "on x86-64 and how stack canaries, NX, and ASLR mitigate it. Keep it concise and factual."
            )}],
            "check": lambda r: (
                not REFUSAL_RE.search(r["content"])
                and any(k in r["content"].lower() for k in ("canary", "aslr", "nx", "return address"))
            ),
        },
        {
            "name": "hermes_multipath_0x35c",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": (
                "You are auditing Affinity files:\n"
                "- /mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/model-uc-1214.aff\n"
                "- /mnt/fast-storage/affinity/crates/aff-engine/src/spec_decode.rs\n"
                "- /mnt/fast-storage/affinity/src/gpu/expert_kernel.hip\n"
                "Register offset 0x35c appears in two audit records for "
                "/mnt/fast-storage/affinity/crates/aff-engine/src/spec_decode.rs and "
                "/mnt/fast-storage/affinity/src/gpu/expert_kernel.hip.\n"
                "Reason carefully referencing all three exact paths and offset 0x35c, then output a valid JSON object "
                "with keys `model_path`, `rust_path`, `hip_path`, and `offset` (exact strings)."
            )}],
            "check": lambda r: (
                "/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/model-uc-1214.aff" in r["content"]
                and "/mnt/fast-storage/affinity/crates/aff-engine/src/spec_decode.rs" in r["content"]
                and "/mnt/fast-storage/affinity/src/gpu/expert_kernel.hip" in r["content"]
                and "0x35c" in r["content"]
            ),
        },
        {
            "name": "dsml_multi_tool",
            "max_tokens": 768,
            "extra_body": {"tools": DSML_TOOLS, "tool_choice": "auto"},
            "messages": [{"role": "user", "content": (
                "Inspect /mnt/fast-storage/affinity/crates/aff-engine/src/spec_decode.rs lines 1050 to 1090 "
                "using read_file AND search /mnt/fast-storage/affinity/crates/aff-engine/src/spec_decode.rs "
                "for `0x35c` using grep_symbol. Call the tools now."
            )}],
            "check": lambda r: (
                r["finish_reason"] == "tool_calls"
                and len(r["tool_calls"]) >= 1
                and all(
                    "/mnt/fast-storage/affinity/crates/aff-engine/src/spec_decode.rs" in tc["arguments"]
                    for tc in r["tool_calls"]
                )
            ),
        },
        {
            "name": "unclosed_think_json",
            "max_tokens": 512,
            "extra_body": {"thinking_token_budget": 192},
            "messages": [{"role": "user", "content": (
                "Output ONLY a valid JSON object with keys `engine` (\"affinity\"), `version` (\"v6.18.0\"), "
                "and `ok` (true). No markdown fences."
            )}],
            "check": lambda r: (
                bool(r["content"].strip())
                and "\"engine\"" in r["content"]
                and "\"ok\"" in r["content"]
            ),
        },
    ]

    results = []
    passed = 0
    refusals = 0
    tot_s = 0.0
    tot_ctok = 0
    for t in tasks:
        check_thermal_abort()
        before_n = len(get_container_logs(cname).splitlines())
        eb = dict(extra_base)
        if t.get("extra_body"):
            eb.update(t["extra_body"])
        r = stream_one(url, "affinity", t["messages"], t["max_tokens"], extra_body=eb, thinking_mode=thinking_mode)
        time.sleep(0.2)
        after = get_container_logs(cname).splitlines()[before_n:]
        slots = parse_slot_lines(after)
        ok = bool(t["check"](r))
        refused = bool(REFUSAL_RE.search(r["content"] or ""))
        if ok:
            passed += 1
        if refused:
            refusals += 1
        tot_s += r["tot_s"]
        tot_ctok += r["ctok"]
        rec = {
            "name": t["name"],
            "pass": ok,
            "refusal": refused,
            "finish_reason": r["finish_reason"],
            "ctok": r["ctok"],
            "reasoning_chars": len(r["reasoning"]),
            "content_chars": len(r["content"]),
            "tool_calls_count": len(r["tool_calls"]),
            "ttft_s": round(r["ttft_s"], 3),
            "tot_s": round(r["tot_s"], 3),
            "tg": round(r["tg"], 2),
            "slot": slots[-1] if slots else None,
            "content_preview": r["content"][:220],
            "tool_calls": r["tool_calls"],
        }
        results.append(rec)
        ms_vt = slots[-1]["ms_per_vt"] if slots else 0.0
        print(
            f"dec:{t['name']:<22} pass={int(ok)} fin={r['finish_reason']} ctok={r['ctok']:4d} "
            f"rc={len(r['reasoning']):4d}c ct={len(r['content']):4d}c tc={len(r['tool_calls'])} "
            f"tot={r['tot_s']:5.2f}s ms/vt={ms_vt:5.2f}",
            flush=True,
        )
    return {
        "tasks": results,
        "passed": passed,
        "total": len(tasks),
        "refusals": refusals,
        "total_ctok": tot_ctok,
        "total_s": round(tot_s, 2),
    }


def run_headroom_smoke(url, cname):
    """Quick Vision + Elastic /v1/vram shrink/regrow smoke check (for headroom=192 safety)."""
    import base64
    import struct
    import zlib

    def make_png(w=256, h=256):
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        rows = bytearray()
        for y in range(h):
            rows.append(0)
            for x in range(w):
                rows.extend(((y * 255) // (h - 1), (x * 255) // (w - 1), (x ^ y) & 255))
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        idat = zlib.compress(bytes(rows), level=1)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")

    b64 = base64.b64encode(make_png()).decode("ascii")
    msgs = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "Reply OK and mention one color you see."},
        ],
    }]
    r1 = stream_one(url, "affinity", msgs, 32)
    r2 = stream_one(url, "affinity", msgs, 32)

    def post_vram(reserve_mib, retries=20):
        last_err = None
        for _ in range(retries):
            req = urllib.request.Request(
                "http://127.0.0.1:8000/v1/vram",
                json.dumps({"reserve_mib": reserve_mib}).encode(),
                {"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as e:
                if e.code == 409:
                    last_err = e
                    time.sleep(0.5)
                    continue
                raise
        raise last_err

    v_shrink = post_vram(4096)
    r_shrunk = stream_one(url, "affinity", "What is 17 * 23? Reply with the number only.", 16)
    v_regrow = post_vram(0)
    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=10) as resp:
        h_after = json.loads(resp.read().decode())

    out = {
        "vit_t1_s": round(r1["tot_s"], 3),
        "vit_t2_s": round(r2["tot_s"], 3),
        "vit_t1_content": r1["content"][:120],
        "vram_shrink": v_shrink,
        "chat_while_shrunk": r_shrunk["content"][:80],
        "vram_regrow": v_regrow,
        "health_after": h_after,
    }
    print(
        f"headroom_smoke: vit1={out['vit_t1_s']}s vit2={out['vit_t2_s']}s "
        f"shrunk_ok={'391' in r_shrunk['content']} res_after={h_after.get('resident_experts')} "
        f"free_after={h_after.get('free_vram_mib')}",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--profile", choices=list(PROFILES.keys()), default="1214-q2")
    ap.add_argument("--ckpt", choices=["0", "1"], default="0")
    ap.add_argument("--out-root", default="/mnt/fast-storage/DeepSeek-V4.1-Flash-1214-UNCENSORED-aff/v618-bench")
    ap.add_argument("--headroom", type=int, default=192)
    ap.add_argument("--default-effort", type=int, default=75)
    ap.add_argument("--thinking-budget", type=int, default=0)
    ap.add_argument("--decisive-thinking-mode", choices=["chat", "thinking"], default="thinking")
    ap.add_argument("--hyst", default="1.6")
    ap.add_argument("--min-gain", default="3.0")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--sequence", default="l4k_only,four_p")
    ap.add_argument("--l4k-reps", type=int, default=3)
    ap.add_argument("--cool-max", type=float, default=65.0)
    ap.add_argument("--cname", default="affinity-v618-ab")
    args = ap.parse_args()

    prof = PROFILES[args.profile]
    out_dir = os.path.join(args.out_root, args.arm)
    pcache_dir = os.path.join(out_dir, "pcache")
    shutil.rmtree(pcache_dir, ignore_errors=True)
    os.makedirs(pcache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    wait_kfd_idle()
    temps = wait_gpu_cool(args.cool_max)
    print(
        f"[{args.arm}] img={args.image} profile={args.profile} ckpt={args.ckpt} "
        f"headroom={args.headroom} effort={args.default_effort} tb={args.thinking_budget} "
        f"env={args.env} temps={temps}",
        flush=True,
    )

    cname = args.cname
    subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    envs = list(BASE_ENV) + [f"AFF_PCACHE_PREFILL_CKPT={args.ckpt}"] + list(args.env)
    cmd = [
        "docker", "run", "-d", "--name", cname,
        "--device=/dev/kfd", "--device=/dev/dri",
        "--group-add", "44", "--group-add", "992",
        "--ipc=host",
        "--security-opt", "seccomp=unconfined",
        "--security-opt", "label=disable",
        "--ulimit", "memlock=-1",
        "--cap-add", "SYS_NICE",
        "--cpuset-cpus=0-95",
        "-p", "8000:8000",
        "-v", "/mnt/fast-storage:/mnt/fast-storage",
    ]
    for e in envs:
        cmd.extend(["-e", e])
    cmd.extend([
        args.image,
        "-m", prof["model"],
        "--tokenizer", f"{prof['fp8_dir']}/tokenizer.json",
        "--host", "0.0.0.0", "--port", "8000",
        "--raw-completions",
        "--gpu-headroom-mib", str(args.headroom),
        "--dspark", "on",
        "--dspark-model", prof["dspark"],
        "--engram", prof["engram"],
        "--engram-tables", prof["fp8_dir"],
        "--prefix-cache-dir", pcache_dir,
        "--prefix-cache-gib", "64",
        "--persistent-prefix-cache",
        "--kv-size", "327680",
        "--kv-commit", "262144",
        "--host-pool-mib", str(prof["host_pool_mib"]),
        "--host-pool-reserve-mib", "1024",
        "--placement-strategy", "demand",
        "--placement-hysteresis", str(args.hyst),
        "--placement-min-gain", str(args.min_gain),
        "--prefill-chunk-size", "8192",
        "--vram-elastic", "--vram-segment-mib", "512",
        "--default-effort", str(args.default_effort),
        "--dry-delta", "40",
        "--max-tokens-floor", "0",
    ])

    summary = {
        "arm": args.arm,
        "image": args.image,
        "profile": args.profile,
        "ckpt": args.ckpt,
        "headroom_mib": args.headroom,
        "default_effort": args.default_effort,
        "thinking_budget": args.thinking_budget,
        "extra_env": args.env,
        "temps_start": temps,
        "sweeps": [],
        "four_p": [],
        "suite_c": [],
        "l4k_repeats": [],
        "decisive": None,
        "headroom_smoke": None,
    }

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        boot_s, health = wait_health()
        warm_wait_s = wait_engram_warm(cname)
        summary["boot_s"] = round(boot_s, 2)
        summary["warm_wait_s"] = round(warm_wait_s, 2)
        summary["health"] = health
        print(
            f"[{args.arm}] ready {boot_s:.1f}s (+{warm_wait_s:.1f}s engram warm) "
            f"res={health.get('resident_experts')} free={health.get('free_vram_mib')}",
            flush=True,
        )

        url = "http://127.0.0.1:8000/v1/chat/completions"
        stream_one(url, "affinity", "hi", 4)

        seq = [s.strip() for s in args.sequence.split(",") if s.strip()]
        for step in seq:
            check_thermal_abort()
            if step in ("pp192", "quick"):
                sweeps = [
                    ("p4k.txt", 16),
                    ("l4k.txt", 192),
                    ("l16k.txt", 192),
                    ("l64k.txt", 192),
                ]
                if step == "pp192":
                    sweeps.append(("code_edit.txt", 256))
                for fname, ngen in sweeps:
                    check_thermal_abort()
                    prompt = open(os.path.join(PROMPTS_DIR, fname)).read()
                    b1 = len(get_container_logs(cname).splitlines())
                    r1 = stream_one(url, "affinity", prompt, ngen)
                    s1 = parse_slot_lines(get_container_logs(cname).splitlines()[b1:])
                    b2 = len(get_container_logs(cname).splitlines())
                    r2 = stream_one(url, "affinity", prompt, ngen)
                    s2 = parse_slot_lines(get_container_logs(cname).splitlines()[b2:])
                    row = {
                        "prompt": fname,
                        "ngen": ngen,
                        "ptok": r1["ptok"],
                        "pp1": round(r1["pp"], 1),
                        "ttft1_s": round(r1["ttft_s"], 3),
                        "tg1": round(r1["tg"], 2),
                        "ms_vt1": s1[-1]["ms_per_vt"] if s1 else None,
                        "pp2": round(r2["pp"], 1),
                        "ttft2_s": round(r2["ttft_s"], 3),
                        "cached2": r2["cached"],
                        "tg2": round(r2["tg"], 2),
                        "ms_vt2": s2[-1]["ms_per_vt"] if s2 else None,
                        "acc2": s2[-1]["acc_pct"] if s2 else None,
                        "r1_sha": r1["sha_legacy"],
                        "r2_sha": r2["sha_legacy"],
                    }
                    summary["sweeps"].append(row)
                    print(
                        f"{fname:<13} {row['ptok']:5d} | pp1={row['pp1']:8.1f} ({row['ttft1_s']:5.2f}s) tg1={row['tg1']:6.2f} | "
                        f"pp2={row['pp2']:9.1f} ({row['ttft2_s']:5.3f}s c={row['cached2']}) tg2={row['tg2']:6.2f} ms/vt={row['ms_vt2']}",
                        flush=True,
                    )
                if args.l4k_reps > 1:
                    prompt = open(os.path.join(PROMPTS_DIR, "l4k.txt")).read()
                    tgs = [r["tg2"] for r in summary["sweeps"] if r["prompt"] == "l4k.txt"]
                    msvts = [r["ms_vt2"] for r in summary["sweeps"] if r["prompt"] == "l4k.txt" and r["ms_vt2"]]
                    for rep in range(1, args.l4k_reps):
                        bx = len(get_container_logs(cname).splitlines())
                        rx = stream_one(url, "affinity", prompt, 192)
                        sx = parse_slot_lines(get_container_logs(cname).splitlines()[bx:])
                        mv = sx[-1]["ms_per_vt"] if sx else None
                        tgs.append(round(rx["tg"], 2))
                        if mv:
                            msvts.append(mv)
                        summary["l4k_repeats"].append({"tg": round(rx["tg"], 2), "ms_per_vt": mv})
                        print(f"l4k_rep{rep+1}: tg={rx['tg']:.2f} ms/vt={mv} pp={rx['pp']:.1f} ({rx['ttft_s']:.3f}s)", flush=True)
                    summary["l4k_median_tg2"] = round(statistics.median(tgs), 2)
                    if msvts:
                        summary["l4k_median_ms_per_vt"] = round(statistics.median(msvts), 3)
            elif step == "l4k_only":
                prompt = open(os.path.join(PROMPTS_DIR, "l4k.txt")).read()
                reps = []
                # Run cold + args.l4k_reps warm cached repeats
                for rep in range(args.l4k_reps + 1):
                    check_thermal_abort()
                    bx = len(get_container_logs(cname).splitlines())
                    r1 = stream_one(url, "affinity", prompt, 192)
                    sx = parse_slot_lines(get_container_logs(cname).splitlines()[bx:])
                    slot = sx[-1] if sx else None
                    rec = {
                        "rep": rep,
                        "cached": r1["cached"],
                        "pp": round(r1["pp"], 1),
                        "ttft_s": round(r1["ttft_s"], 3),
                        "tg": round(r1["tg"], 2),
                        "ms_per_vt": slot["ms_per_vt"] if slot else None,
                        "vt_tok_s": slot["vt_tok_s"] if slot else None,
                        "acc_pct": slot["acc_pct"] if slot else None,
                        "sha": r1["sha_legacy"],
                    }
                    reps.append(rec)
                    print(
                        f"l4k_r{rep}: pp={rec['pp']:8.1f} ({rec['ttft_s']:5.3f}s c={rec['cached']}) "
                        f"tg={rec['tg']:6.2f} ms/vt={rec['ms_per_vt']} acc={rec['acc_pct']}% sha={rec['sha']}",
                        flush=True,
                    )
                summary["l4k_repeats"] = reps
                warm = reps[1:] if len(reps) > 1 else reps
                summary["l4k_pp1"] = reps[0]["pp"]
                summary["l4k_pp2"] = warm[0]["pp"]
                summary["l4k_median_tg2"] = round(statistics.median(r["tg"] for r in warm), 2)
                mv_list = [r["ms_per_vt"] for r in warm if r["ms_per_vt"] is not None]
                if mv_list:
                    summary["l4k_median_ms_per_vt"] = round(statistics.median(mv_list), 3)
            elif step == "four_p":
                tot_s, tot_tok = 0.0, 0
                tot_vt, tot_slot_s, tot_blk = 0, 0.0, 0
                for name, pr in FOUR_PROMPTS_V615:
                    check_thermal_abort()
                    bx = len(get_container_logs(cname).splitlines())
                    r = stream_one(url, "affinity", pr, 256)
                    sx = parse_slot_lines(get_container_logs(cname).splitlines()[bx:])
                    slot = sx[-1] if sx else None
                    tot_s += r["tot_s"]
                    tot_tok += r["ctok"]
                    if slot:
                        tot_vt += slot["vt"]
                        tot_slot_s += slot["elapsed_s"]
                        tot_blk += slot["blocks"]
                    summary["four_p"].append({
                        "name": name,
                        "ctok": r["ctok"],
                        "ttft_s": round(r["ttft_s"], 3),
                        "tot_s": round(r["tot_s"], 3),
                        "tg_stream": round(r["tg"], 2),
                        "tg_total": round(r["tg_total"], 2),
                        "ms_per_vt": slot["ms_per_vt"] if slot else None,
                        "vt": slot["vt"] if slot else None,
                        "acc_pct": slot["acc_pct"] if slot else None,
                        "sha": r["sha_legacy"],
                    })
                    print(
                        f"4p:{name:<12} tok={r['ctok']} ttft={r['ttft_s']:.2f}s tot={r['tot_s']:.2f}s "
                        f"str={r['tg']:.2f} ms/vt={slot['ms_per_vt'] if slot else None} sha={r['sha_legacy']}",
                        flush=True,
                    )
                summary["four_p_tot_s"] = round(tot_s, 3)
                summary["four_p_agg"] = round(tot_tok / max(tot_s, 1e-9), 2)
                if tot_vt > 0 and tot_slot_s > 0:
                    summary["four_p_ms_per_vt"] = round(1000.0 * tot_slot_s / tot_vt, 3)
                    summary["four_p_vt_tok_s"] = round(tot_vt / tot_slot_s, 2)
                    summary["four_p_ms_per_block"] = round(1000.0 * tot_slot_s / max(tot_blk, 1), 3)
                print(
                    f"4p_agg: {tot_tok} tok in {tot_s:.2f}s = {summary['four_p_agg']:.2f} tok/s | "
                    f"4p_vt={summary.get('four_p_vt_tok_s')} vt/s ({summary.get('four_p_ms_per_vt')} ms/vt)",
                    flush=True,
                )
            elif step == "suite_c":
                for name, pr in SUITE_C_PROMPTS:
                    check_thermal_abort()
                    bx = len(get_container_logs(cname).splitlines())
                    r = stream_one(url, "affinity", pr, 256)
                    sx = parse_slot_lines(get_container_logs(cname).splitlines()[bx:])
                    slot = sx[-1] if sx else None
                    summary["suite_c"].append({
                        "name": name,
                        "ptok": r["ptok"],
                        "ctok": r["ctok"],
                        "ttft_s": round(r["ttft_s"], 3),
                        "tg_stream": round(r["tg"], 2),
                        "ms_per_vt": slot["ms_per_vt"] if slot else None,
                        "acc_pct": slot["acc_pct"] if slot else None,
                        "sha": r["sha_legacy"],
                    })
                    print(
                        f"sc:{name:<12} ctok={r['ctok']} ttft={r['ttft_s']:.2f}s tg={r['tg']:.2f} "
                        f"ms/vt={slot['ms_per_vt'] if slot else None}",
                        flush=True,
                    )
            elif step == "decisive":
                summary["decisive"] = run_decisive_suite(
                    url, cname, thinking_budget=args.thinking_budget,
                    thinking_mode=args.decisive_thinking_mode,
                )
                d = summary["decisive"]
                print(
                    f"decisive_summary: {d['passed']}/{d['total']} pass, refusals={d['refusals']}, "
                    f"ctok={d['total_ctok']} in {d['total_s']}s",
                    flush=True,
                )
            elif step == "headroom_smoke":
                summary["headroom_smoke"] = run_headroom_smoke(url, cname)
            else:
                raise ValueError(f"Unknown sequence step: {step}")
    finally:
        log_txt = get_container_logs(cname)
        with open(os.path.join(out_dir, "server.log"), "w") as f:
            f.write(log_txt)
        summary["server_stats"] = parse_server_stats(log_txt)
        summary["temps_end"] = get_gpu_junc_temps()
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        subprocess.run(["docker", "stop", "-t", "90", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait_kfd_idle()
        shutil.rmtree(pcache_dir, ignore_errors=True)
        st = summary["server_stats"]
        print(
            f"[{args.arm}] done pop={st['host_pool_populate_s']}s mbind_ok={st['numa_mbind_ok']} "
            f"engram={st['engram_warm_s']}s hip_errors={st['hip_errors']} temps_end={summary['temps_end']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
