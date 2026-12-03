#!/usr/bin/env python3
"""Compare two KLEV binary files produced by `affinity --kl-eval`.

Header (32 bytes, little-endian):
  magic[4]       = b"KLEV"
  version        : u32 (1)
  count          : u32 (number of evaluated positions)
  k              : u32 (top-K stored per position)
  vocab_size     : u32
  mean_nll       : f32
  reserved0      : f32 (0.0)
  reserved1      : f32 (0.0)

Per-position record (`16 + k * 8` bytes, little-endian):
  pos            : u32
  target_tok     : u32
  target_nll     : f32
  lse            : f32
  top_ids[k]     : u32[k]
  top_logits[k]  : f32[k]
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import NamedTuple

HEADER_STRUCT = struct.Struct("<4sIIIIfff")
REC_HEAD_STRUCT = struct.Struct("<IIff")


class KlevPosition(NamedTuple):
    pos: int
    target_tok: int
    target_nll: float
    lse: float
    top_ids: tuple[int, ...]
    top_logits: tuple[float, ...]


class KlevFile(NamedTuple):
    version: int
    count: int
    k: int
    vocab_size: int
    header_mean_nll: float
    positions: list[KlevPosition]


def read_klev(path: Path) -> KlevFile:
    data = path.read_bytes()
    if len(data) < HEADER_STRUCT.size:
        raise ValueError(f"{path}: file too small ({len(data)} bytes) for KLEV header")

    magic, version, count, k, vocab_size, header_mean_nll, _r0, _r1 = (
        HEADER_STRUCT.unpack_from(data, 0)
    )
    if magic != b"KLEV":
        raise ValueError(f"{path}: bad magic {magic!r}, expected b'KLEV'")
    if version != 1:
        raise ValueError(f"{path}: unsupported KLEV version {version}")
    if k == 0:
        raise ValueError(f"{path}: invalid top-k = 0")

    rec_size = REC_HEAD_STRUCT.size + k * 8
    expected_size = HEADER_STRUCT.size + count * rec_size
    if len(data) < expected_size:
        raise ValueError(
            f"{path}: truncated file ({len(data)} bytes < expected {expected_size})"
        )

    ids_struct = struct.Struct(f"<{k}I")
    logits_struct = struct.Struct(f"<{k}f")

    positions: list[KlevPosition] = []
    offset = HEADER_STRUCT.size
    for _ in range(count):
        pos, target_tok, target_nll, lse = REC_HEAD_STRUCT.unpack_from(data, offset)
        offset += REC_HEAD_STRUCT.size
        top_ids = ids_struct.unpack_from(data, offset)
        offset += ids_struct.size
        top_logits = logits_struct.unpack_from(data, offset)
        offset += logits_struct.size
        positions.append(
            KlevPosition(
                pos=pos,
                target_tok=target_tok,
                target_nll=target_nll,
                lse=lse,
                top_ids=top_ids,
                top_logits=top_logits,
            )
        )

    return KlevFile(
        version=version,
        count=count,
        k=k,
        vocab_size=vocab_size,
        header_mean_nll=header_mean_nll,
        positions=positions,
    )


def position_top_kl(ref: KlevPosition, cand: KlevPosition) -> float:
    """Compute D_KL(P_ref || P_cand) over ref's top-K support plus tail bin."""
    ref_probs = [math.exp(logit - ref.lse) for logit in ref.top_logits]
    cand_map = {
        tok_id: logit for tok_id, logit in zip(cand.top_ids, cand.top_logits)
    }

    cand_top_mass = math.fsum(math.exp(logit - cand.lse) for logit in cand.top_logits)
    cand_tail_mass = max(1e-30, 1.0 - min(1.0, cand_top_mass))
    cand_min_prob = math.exp(min(cand.top_logits) - cand.lse)

    n_missing = sum(1 for tok_id in ref.top_ids if tok_id not in cand_map)
    fallback_q = (
        max(1e-30, min(cand_min_prob, cand_tail_mass / n_missing))
        if n_missing > 0
        else 1e-30
    )

    kl = 0.0
    sum_p = 0.0
    sum_q = 0.0
    for tok_id, p in zip(ref.top_ids, ref_probs):
        q = (
            math.exp(cand_map[tok_id] - cand.lse)
            if tok_id in cand_map
            else fallback_q
        )
        q = max(1e-30, q)
        sum_p += p
        sum_q += q
        if p > 0.0:
            kl += p * math.log(p / q)

    p_tail = max(0.0, 1.0 - sum_p)
    q_tail = max(1e-30, 1.0 - sum_q)
    if p_tail > 1e-12:
        kl += p_tail * math.log(p_tail / q_tail)

    return max(0.0, kl)


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compare_klev(ref: KlevFile, cand: KlevFile) -> dict[str, float | int]:
    if ref.count != cand.count:
        raise ValueError(
            f"Position count mismatch: ref={ref.count}, cand={cand.count}"
        )
    if ref.count == 0:
        raise ValueError("KLEV files contain 0 positions")

    n = ref.count
    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    top1_agree = 0
    kls: list[float] = []

    for idx in range(n):
        rp = ref.positions[idx]
        cp = cand.positions[idx]
        if rp.pos != cp.pos or rp.target_tok != cp.target_tok:
            raise ValueError(
                f"Position {idx} mismatch: ref=(pos={rp.pos}, tok={rp.target_tok}) "
                f"vs cand=(pos={cp.pos}, tok={cp.target_tok})"
            )
        ref_nll_sum += rp.target_nll
        cand_nll_sum += cp.target_nll
        if rp.top_ids[0] == cp.top_ids[0]:
            top1_agree += 1
        kls.append(position_top_kl(rp, cp))

    mean_ref_nll = ref_nll_sum / n
    mean_cand_nll = cand_nll_sum / n
    ref_ppl = math.exp(mean_ref_nll)
    cand_ppl = math.exp(mean_cand_nll)
    ppl_ratio = cand_ppl / ref_ppl if ref_ppl > 0.0 else float("nan")
    mean_nll_delta = mean_cand_nll - mean_ref_nll

    kls_sorted = sorted(kls)
    return {
        "n_positions": n,
        "ref_ppl": ref_ppl,
        "cand_ppl": cand_ppl,
        "ppl_ratio": ppl_ratio,
        "mean_nll_delta": mean_nll_delta,
        "mean_top64_kl": math.fsum(kls) / n,
        "median_top64_kl": percentile(kls_sorted, 50.0),
        "p95_top64_kl": percentile(kls_sorted, 95.0),
        "p99_top64_kl": percentile(kls_sorted, 99.0),
        "top1_agree_pct": 100.0 * top1_agree / n,
    }


def format_table(metrics: dict[str, float | int]) -> str:
    rows = [
        ("n_positions", f"{metrics['n_positions']}"),
        ("ref_ppl", f"{metrics['ref_ppl']:.6f}"),
        ("cand_ppl", f"{metrics['cand_ppl']:.6f}"),
        ("ppl_ratio", f"{metrics['ppl_ratio']:.6f}"),
        ("mean_nll_delta", f"{metrics['mean_nll_delta']:+.6f}"),
        ("mean_top64_kl", f"{metrics['mean_top64_kl']:.6f}"),
        ("median_top64_kl", f"{metrics['median_top64_kl']:.6f}"),
        ("p95_top64_kl", f"{metrics['p95_top64_kl']:.6f}"),
        ("p99_top64_kl", f"{metrics['p99_top64_kl']:.6f}"),
        ("top1_agree_pct", f"{metrics['top1_agree_pct']:.2f}%"),
    ]
    w_key = max(len(k) for k, _ in rows)
    w_val = max(len(v) for _, v in rows)
    sep = f"+-{'-' * w_key}-+-{'-' * w_val}-+"
    lines = [sep, f"| {'metric':<{w_key}} | {'value':>{w_val}} |", sep]
    for k, v in rows:
        lines.append(f"| {k:<{w_key}} | {v:>{w_val}} |")
    lines.append(sep)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two KLEV logit-eval files from `affinity --kl-eval`."
    )
    parser.add_argument("ref_bin", type=Path, help="Reference KLEV binary (e.g. ref.bin)")
    parser.add_argument("cand_bin", type=Path, help="Candidate KLEV binary (e.g. cand.bin)")
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only the JSON summary (omit human-readable table)",
    )
    args = parser.parse_args(argv)

    ref = read_klev(args.ref_bin)
    cand = read_klev(args.cand_bin)
    metrics = compare_klev(ref, cand)

    if not args.json_only:
        print(format_table(metrics))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
