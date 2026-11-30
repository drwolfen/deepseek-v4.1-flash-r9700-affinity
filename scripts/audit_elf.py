#!/usr/bin/env python3
import os
import re
import struct
import subprocess
import sys
import tempfile

LLVM_BIN = "/opt/rocm/lib/llvm/bin"
READELF = os.path.join(LLVM_BIN, "llvm-readelf")
OBJDUMP = os.path.join(LLVM_BIN, "llvm-objdump")

WATCH_PATTERNS = [
    "tp_ar_batch_hc_expand_kernel",
    "batch_gemm_fp8_kernel",
    "batch_gemm_fp8_multi_kernel",
    "expert_gemm_wmma_kernel",
    "markov_step_kernel",
    "markov_step_fp8_g128_kernel",
    "matvec_fp8_g128_multix_kernel",
    "hcn_norm_kernel",
    "hcn_norm_v41_kernel",
    "engram_gate_tok_v2_kernel",
    "idx_topk_mask_kernel",
    "flash_kernel",
    "batch_hc_fused_kernel",
    "tp_ar_fp8_hc_expand_kernel",
]

BUFFER_LOAD_RE = re.compile(
    r"\bbuffer_load_(b128|b96|b64|b32|[iu]16|[iu]8)\b([^\n]*)"
)


def extract_bundles(bin_path: str):
    sec_out = subprocess.check_output([READELF, "-S", bin_path], text=True)
    m = re.search(
        r"\.hip_fatbin\s+\S+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)",
        sec_out,
    )
    if not m:
        raise RuntimeError(f"No .hip_fatbin in {bin_path}")
    sec_off, sec_sz = int(m.group(1), 16), int(m.group(2), 16)
    with open(bin_path, "rb") as f:
        f.seek(sec_off)
        data = f.read(sec_sz)

    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    pos = 0
    code_objs = []
    while True:
        idx = data.find(magic, pos)
        if idx < 0:
            break
        n_entries = struct.unpack_from("<Q", data, idx + len(magic))[0]
        cur = idx + len(magic) + 8
        for _ in range(n_entries):
            e_off, e_sz, id_len = struct.unpack_from("<QQQ", data, cur)
            cur += 24
            tid = data[cur : cur + id_len].decode("utf-8", errors="replace")
            cur += id_len
            if "gfx1201" in tid and e_sz > 0:
                blob = data[idx + e_off : idx + e_off + e_sz]
                if blob[:4] == b"\x7fELF":
                    code_objs.append((tid, blob))
        pos = idx + len(magic)
    return code_objs


def parse_kernel_notes(notes_text: str):
    kernels = []
    in_kernels = False
    cur = None
    for raw in notes_text.splitlines():
        line = raw.rstrip()
        s = line.strip()
        if s == "amdhsa.kernels:":
            in_kernels = True
            continue
        if in_kernels and not line.startswith(" ") and s and not s.startswith("-"):
            in_kernels = False
            if cur:
                kernels.append(cur)
                cur = None
            continue
        if not in_kernels:
            continue
        if s.startswith("- ."):
            if cur:
                kernels.append(cur)
            cur = {}
            s = s[2:].strip()
        if cur is not None and ":" in s and s.startswith("."):
            k, v = s.split(":", 1)
            k = k.strip()
            v = v.strip().strip("'\"")
            if re.fullmatch(r"-?\d+", v):
                v = int(v)
            cur[k] = v
    if cur:
        kernels.append(cur)
    return kernels


def is_preexisting_nh8_liveone_sgpr(name: str, priv: int, vspill: int) -> bool:
    return (
        priv == 0
        and vspill == 0
        and bool(
            re.search(
                r"tp_ar_batch_hc_expand_kernelILj8ELb[01]ELb1ELb1ELb[01]ELb[01]ELb0ELb[01]ELb0EE",
                name,
            )
        )
    )


def audit_binary(bin_path: str):
    code_objs = extract_bundles(bin_path)
    total_kernels = 0
    preexisting_spills = []
    new_spills = []
    flash2_over = []
    watched = []
    buf_counts = {}
    expert_b96 = 0

    with tempfile.TemporaryDirectory() as td:
        for i, (tid, blob) in enumerate(code_objs):
            elf_path = os.path.join(td, f"co_{i}.elf")
            with open(elf_path, "wb") as f:
                f.write(blob)
            notes = subprocess.check_output([READELF, "--notes", elf_path], text=True)
            kernels = parse_kernel_notes(notes)
            total_kernels += len(kernels)
            for k in kernels:
                name = str(k.get(".name", ""))
                priv = int(k.get(".private_segment_fixed_size", 0))
                vspill = int(k.get(".vgpr_spill_count", 0))
                sspill = int(k.get(".sgpr_spill_count", 0))
                vgpr = int(k.get(".vgpr_count", 0))
                sgpr = int(k.get(".sgpr_count", 0))
                lds = int(k.get(".group_segment_fixed_size", 0))
                if priv > 0 or vspill > 0 or sspill > 0:
                    entry = (name, priv, vspill, sspill, vgpr, sgpr, lds)
                    if is_preexisting_nh8_liveone_sgpr(name, priv, vspill):
                        preexisting_spills.append(entry)
                    else:
                        new_spills.append(entry)
                if "flash_kernelILj2E" in name and (vgpr > 240 or lds > 21504):
                    flash2_over.append((name, vgpr, sgpr, lds))
                for pat in WATCH_PATTERNS:
                    if pat in name:
                        watched.append((pat, name, vgpr, sgpr, lds, priv, vspill, sspill))
                        break

            dis = subprocess.check_output(
                [OBJDUMP, "-d", "-C", "--mcpu=gfx1201", elf_path], text=True
            )
            cur_fn = ""
            for line in dis.splitlines():
                if line.endswith(">:") and "<" in line:
                    cur_fn = line
                    continue
                m = BUFFER_LOAD_RE.search(line)
                if m:
                    width = m.group(1)
                    rest = m.group(2)
                    if "TH_LOAD_NT_RT" in rest:
                        th = "TH_LOAD_NT_RT"
                    elif "TH_LOAD_NT_HT" in rest:
                        th = "TH_LOAD_NT_HT"
                    elif "TH_LOAD_NT" in rest:
                        th = "TH_LOAD_NT"
                    else:
                        th = "OTHER"
                    key = (width, th)
                    buf_counts[key] = buf_counts.get(key, 0) + 1
                    if width == "b96" and "expert_gemm_wmma_kernel" in cur_fn:
                        expert_b96 += 1

    print(f"=== AUDIT {bin_path} ===")
    print(f"gfx1201 code_objects={len(code_objs)} total_kernels={total_kernels}")
    print(
        f"new_spills_or_scratch={len(new_spills)} "
        f"preexisting_nh8_liveone_sgpr_spills={len(preexisting_spills)} "
        f"flash2_budget_violations={len(flash2_over)}"
    )
    for b in new_spills:
        print("  NEW_BAD:", b)
    for f2 in flash2_over:
        print("  FLASH2_OVER:", f2)

    print("Watched kernels summary (count, vgpr min..max, sgpr min..max, lds min..max):")
    for pat in WATCH_PATTERNS:
        rows = [w for w in watched if w[0] == pat]
        if not rows:
            continue
        vg = [r[2] for r in rows]
        sg = [r[3] for r in rows]
        ld = [r[4] for r in rows]
        sp = sum(r[5] + r[6] + r[7] for r in rows)
        print(
            f"  {pat:30s}: n={len(rows):3d} vgpr={min(vg):3d}..{max(vg):3d} "
            f"sgpr={min(sg):3d}..{max(sg):3d} lds={min(ld):5d}..{max(ld):5d} spill+priv={sp}"
        )
        if pat in ("flash_kernel", "engram_gate_tok_v2_kernel", "tp_ar_fp8_hc_expand_kernel", "batch_hc_fused_kernel"):
            for r in sorted(rows, key=lambda x: (x[2], x[1])):
                print(f"    -> vgpr={r[2]:3d} sgpr={r[3]:3d} lds={r[4]:5d} {r[1]}")

    print("buffer_load instructions by (width, th):")
    for k in sorted(buf_counts):
        print(f"  buffer_load_{k[0]:4s} {k[1]:14s}: {buf_counts[k]}")
    print(f"expert_gemm_wmma_kernel buffer_load_b96 count: {expert_b96}")
    return len(new_spills) == 0 and len(flash2_over) == 0


def main():
    ok = True
    for p in sys.argv[1:]:
        if not audit_binary(p):
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
