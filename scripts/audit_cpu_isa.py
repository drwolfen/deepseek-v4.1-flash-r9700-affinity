#!/usr/bin/env python3
"""Audit ELF/archive binaries for baseline x86-64 CPU ISA compliance.

Ensures higher-ISA instructions only appear inside runtime-dispatched functions
suffixed with their target ISA tier (`_avx1`, `_avx2`, `_avx512`, `_avx512vbmi`).
"""

import argparse
import os
import re
import subprocess
import sys

OBJDUMP_CANDIDATES = [
    "/opt/rocm/lib/llvm/bin/llvm-objdump",
    "/usr/bin/objdump",
]

FN_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:$")
ZMM_OR_K_RE = re.compile(r"%zmm\d+|\{k[0-7]\}|\bk(?:mov|or|and|xor|not|test|shift)[bwdq]\b|%k[0-7]\b")
VBMI_RE = re.compile(r"\b(?:vpmultishiftqb|vpermb|vpermi2b|vpermt2b)\b")
FMA_RE = re.compile(r"\bvf(?:madd|msub|nmadd|nmsub)(?:add|sub)?[0-9]{3}[ps][sd]\b")
F16C_RE = re.compile(r"\bvcvt(?:ph2ps|ps2ph)\b")
AVX512_ONLY_INSN_RE = re.compile(r"\bvpermt2[psdwq]+\b|\bvpternlog[dq]\b|\bvmovdqu(?:8|16|32|64)\b")
AVX2_256_INT_RE = re.compile(
    r"\bv(?:p(?:add|sub|mul|madd|and|or|xor|cmp|sll|srl|sra|srlv|sllv|srav|movmsk|"
    r"broadcast|shuf|unpck|pack|blend|align|perm|gather|pmov|abs|min|max|avg)|"
    r"extracti128|inserti128|perm2i128|perm[dq]|gatherd?[ps]s|i32gather)\b.*%ymm\d+"
)
ANY_VEX_RE = re.compile(r"\bv[a-z0-9_]+\b")

# Runtime-dispatched x86 target leaves explicitly annotated with AFF_TARGET_*
TIER_MARKERS = {
    "VBMI": ("avx512vbmi",),
    "AVX512": ("_avx512", "avx512"),
    "AVX2": ("_avx2",),
    "AVX1": ("_avx1",),
}


def pick_objdump() -> str:
    for c in OBJDUMP_CANDIDATES:
        if os.path.exists(c):
            return c
    raise RuntimeError("No objdump tool found")


def classify_fn(fn_name: str) -> str:
    low = fn_name.lower()
    if "avx512vbmi" in low:
        return "VBMI"
    if "_avx512" in low or "::avx512" in low:
        return "AVX512"
    if (
        "_avx2" in low
        or "::avx2::" in low
        or "compiler_builtins::math::libm_math::arch::x86::fma::fma_with_fma" in low
        or "compiler_builtins::math::libm_math::arch::x86::fma::fmaf_with_fma" in low
        # Verified runtime-dispatched via std::arch::is_x86_feature_detected!("avx2"/"avx"+"fma")
        or "moxcms::conversions::avx::" in low
        or ("pxfm::" in low and low.endswith("_fma_impl"))
        or "zune_jpeg::color_convert::avx::ycbcr_to_rgba_unsafe" in low
    ):
        return "AVX2"
    if "_avx1" in low or "::avx1" in low:
        return "AVX1"
    return "BASELINE"


def audit_target(objdump: str, path: str, mode: str, is_rust: bool = False) -> list[str]:
    cmd = [objdump, "-d", "-C", path]
    if "llvm-objdump" in objdump:
        cmd.insert(2, "--x86-asm-syntax=att")
    out = subprocess.check_output(cmd, text=True, errors="replace")

    tier = "BASELINE"
    cur_fn = "<start>"
    violations = []

    for line in out.splitlines():
        hm = FN_HEADER_RE.match(line.strip())
        if hm:
            cur_fn = hm.group(1)
            tier = classify_fn(cur_fn)
            continue
        if "\t" not in line:
            continue
        # llvm-objdump uses tabs between bytes and mnemonic and between mnemonic and operands.
        insn = re.sub(r"\s+", " ", line.split("\t", 1)[-1]).strip()
        if not insn or insn.startswith("."):
            continue

        # Check highest-tier requirements regardless of build mode.
        if ZMM_OR_K_RE.search(insn) and tier not in ("AVX512", "VBMI"):
            violations.append(f"{os.path.basename(path)} {cur_fn} [{tier}]: ZMM/opmask `{insn}`")
            continue
        if VBMI_RE.search(insn) and tier != "VBMI":
            violations.append(f"{os.path.basename(path)} {cur_fn} [{tier}]: VBMI `{insn}`")
            continue
        if AVX512_ONLY_INSN_RE.search(insn) and tier not in ("AVX512", "VBMI"):
            violations.append(f"{os.path.basename(path)} {cur_fn} [{tier}]: AVX512-only `{insn}`")
            continue
        if (FMA_RE.search(insn) or F16C_RE.search(insn)) and tier not in ("AVX2", "AVX512", "VBMI"):
            violations.append(f"{os.path.basename(path)} {cur_fn} [{tier}]: FMA/F16C `{insn}`")
            continue
        if AVX2_256_INT_RE.search(insn) and tier not in ("AVX2", "AVX512", "VBMI"):
            violations.append(f"{os.path.basename(path)} {cur_fn} [{tier}]: AVX2-256i `{insn}`")
            continue

        if mode == "portable" and tier == "BASELINE":
            if "%ymm" in insn or (ANY_VEX_RE.match(insn) and ("%xmm" in insn or "%ymm" in insn or insn.startswith("vzeroupper"))):
                violations.append(f"{os.path.basename(path)} {cur_fn} [{tier}]: VEX/AVX in portable `{insn}`")
                continue

        if is_rust and tier == "BASELINE":
            if mode == "portable" and ("%ymm" in insn or ANY_VEX_RE.match(insn)):
                violations.append(f"{os.path.basename(path)} {cur_fn} [RUST]: VEX/YMM in portable `{insn}`")
            elif mode == "avx" and (FMA_RE.search(insn) or F16C_RE.search(insn) or AVX2_256_INT_RE.search(insn) or ZMM_OR_K_RE.search(insn)):
                violations.append(f"{os.path.basename(path)} {cur_fn} [RUST]: >AVX1 `{insn}`")

    return violations


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["avx", "portable"], required=True)
    ap.add_argument("build_dir")
    args = ap.parse_args()

    objdump = pick_objdump()
    targets = [
        ("affinity", False),
        ("aff-quantize", True),
        ("aff-info", True),
        ("aff-cfgcheck", True),
        ("aff-engramcheck", True),
        ("aff-exphash", True),
        ("aff-fp8check", True),
        ("aff-vitcheck", True),
        ("test_cpu_dispatch", False),
        ("test_ops", False),
        ("test_quant", False),
        ("test_server", False),
        ("test_expert_kernel", False),
        ("test_expert_heat", False),
        ("libaff_rust_accel.a", True),
        ("libaff_rust.a", True),
    ]
    all_violations = []
    checked = 0
    for name, is_rust in targets:
        p = os.path.join(args.build_dir, name)
        if not os.path.exists(p):
            continue
        checked += 1
        vs = audit_target(objdump, p, args.mode, is_rust=is_rust)
        all_violations.extend(vs)
        print(f"audit_cpu_isa [{args.mode}] {name}: {len(vs)} violation(s)")

    if checked == 0:
        print(f"ERROR: no targets found in {args.build_dir}", file=sys.stderr)
        return 2
    for v in all_violations[:50]:
        print("  LEAK:", v)
    if len(all_violations) > 50:
        print(f"  ... and {len(all_violations) - 50} more")
    return 0 if not all_violations else 1


if __name__ == "__main__":
    sys.exit(main())
