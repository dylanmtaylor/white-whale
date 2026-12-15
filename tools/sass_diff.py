#!/usr/bin/env python3
"""SASS identity of the plain kernels against a base revision (WW_PDL, docs/notes/pdl-decode-2026-12-12.md §9).

    python3 tools/sass_diff.py [--base origin/main] [--jobs 3] [--keep DIR] [--table]

Compiles the translation units that include native/pdl.cuh twice, from the base revision (`git archive`) and from
the working tree, with the production nvcc flags of build.rs (`-std=c++17 -O3 -arch=sm_120f`, the release-trace
include, the recipe-prefill flags for moe.cu, -DDS4_FLASHINFER_PREFILL for attention.cu; never -DWW_PDL_CHECK),
dumps each object's SASS with cuobjdump and compares every kernel function by its full SASS text (instructions,
operands, encodings; only the function's name line is dropped).

Names: a converted kernel's plain instantiation is the base kernel with one more template argument, `false`, at the
end (`mx_sum<false>` is the base `mx_sum`, `prepare<true, true, float, false>` is `prepare<true, true, float>`). It
must be byte-identical; its `true` instantiation is new and is reported with its instruction delta. Every other
function present on both sides must be identical too. Exit status 1 when anything differs or a base kernel has no
counterpart.

Needs the CUDA toolkit (CUDA_HOME, default /usr/local/cuda) and, for moe.cu's recipe flags, the pinned Diffbot kernel
(WW_RECIPE_DIR, default /mnt/models/dsv41-flash-1214-exl3/recipe); no GPU.
"""
import argparse
import collections
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ww_env.py, also under python3 -I
import ww_env  # noqa: E402  (WW_RECIPE_DIR with the legacy fallback)

REPO = pathlib.Path(__file__).resolve().parents[1]
CUDA = pathlib.Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
RECIPE = pathlib.Path(ww_env.get("WW_RECIPE_DIR", "/mnt/models/dsv41-flash-1214-exl3/recipe"))
UNITS = ["attention.cu", "dense.cu", "dense_grouped.cu", "hop.cu", "moe.cu", "residual.cu"]
FUNC = re.compile(r"^\s*Function : (\S+)\s*$")


def sh(args, **kw):
    return subprocess.run(args, check=True, capture_output=True, text=True, **kw).stdout


def tree_of(rev, dest):
    """`git archive REV native tools` extracted into dest (the working tree for rev None)."""
    if rev is None:
        return REPO
    dest.mkdir(parents=True)
    data = subprocess.run(["git", "archive", "--format=tar", rev, "native", "tools/prepare_recipe_kernel.py"],
                          cwd=REPO, check=True, capture_output=True).stdout
    tar = dest / "src.tar"
    tar.write_bytes(data)
    with tarfile.open(tar) as t:
        t.extractall(dest, filter="data")
    return dest


def compile_unit(root, unit, out, gen):
    flags = ["-std=c++17", "-O3", "-arch=sm_120f", "-Xcompiler", "-fPIC", "-c", "-include", "native/release_trace.cuh"]
    if unit == "moe.cu":
        flags += ["-DDS4_RECIPE_PREFILL", f"-I{gen}", f"-I{RECIPE / 'kernels/xmoe'}"]
    if unit == "attention.cu":
        flags += ["-DDS4_FLASHINFER_PREFILL"]
    obj = out / unit.replace(".cu", ".o")
    r = subprocess.run([str(CUDA / "bin/nvcc"), *flags, f"native/{unit}", "-o", str(obj)], cwd=root,
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"nvcc failed for {root}/native/{unit}:\n{r.stderr}")
    return obj


def sass_functions(obj):
    """{mangled name: SASS text without the name line} of one object."""
    text = sh([str(CUDA / "bin/cuobjdump"), "-sass", str(obj)])
    funcs, name, body = {}, None, []
    for line in text.splitlines():
        m = FUNC.match(line)
        if m:
            if name:
                funcs[name] = "\n".join(body)
            name, body = m.group(1), []
        elif name is not None:
            if not line.lstrip().startswith("/*"):  # instructions and their encodings only
                continue
            # Runs of whitespace collapsed: cuobjdump pads the operand column to the widest instruction of
            # the whole object, so a new kernel elsewhere in the unit re-aligns every other one (2026-12-13).
            body.append(" ".join(line.split()))
    if name:
        funcs[name] = "\n".join(body)
    # Resource usage (registers, stack, shared, local, constant banks) is part of the identity.
    res, name = sh([str(CUDA / "bin/cuobjdump"), "-res-usage", str(obj)]), None
    for line in res.splitlines():
        m = re.match(r"\s*Function (\S+):\s*$", line)
        if m:
            name = m.group(1)
        elif name in funcs and "REG:" in line:
            funcs[name] += "\n# " + " ".join(line.split())
            name = None
    return funcs


def demangle(names):
    out = sh([str(CUDA / "bin/cu++filt")], input="\n".join(names) + "\n").splitlines()
    return dict(zip(names, out))


def split_template(sig):
    """(name, template args or None, rest) of a demangled `void name<args>(params)`."""
    s = sig[5:] if sig.startswith("void ") else sig
    lt = s.replace("<unnamed>", "_unnamed_").find("<")  # the anonymous namespace is not a template
    paren = s.find("(")
    if lt < 0 or 0 <= paren < lt:
        return s[:paren] if paren >= 0 else s, None, s[paren:] if paren >= 0 else ""
    depth = 0
    for i in range(lt, len(s)):
        if s[i] == "<":
            depth += 1
        elif s[i] == ">":
            depth -= 1
            if depth == 0:
                return s[:lt], s[lt + 1:i], s[i + 1:]
    return s, None, ""


def top_args(args):
    out, depth, cur = [], 0, ""
    for c in args:
        if c in "<(":
            depth += 1
        elif c in ">)":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += c
    out.append(cur.strip())
    return out


def base_key(sig, pdl_flag):
    """The base signature of a branch instantiation whose last template argument is `pdl_flag`, or None."""
    name, args, rest = split_template(sig)
    if args is None:
        return None
    parts = top_args(args)
    if parts[-1] != pdl_flag:
        return None
    head = parts[:-1]
    return f"void {name}<{', '.join(head)}>{rest}" if head else f"{name}{rest}"


TAGS = ("WeightStationary", "DenseGrouped", "RegisterState")


def definition(sig):
    """The kernel definition of an instantiation: its name plus the overload tags leading its parameters
    (`stable_dot(WeightStationary, DenseGrouped)`); template arguments and other parameter types are dropped."""
    name, _, rest = split_template(sig)
    params = top_args(rest[rest.find("(") + 1:rest.rfind(")")]) if "(" in rest else []
    tags = [p for p in params[:2] if p.split("::")[-1] in TAGS or any(p.endswith(t) for t in TAGS)]
    name = name.split("::")[-1]
    return f"{name}({', '.join(t.split('::')[-1] for t in tags)})" if tags else name


def instructions(body):
    return sum(1 for line in body.splitlines() if re.match(r"\s*/\*[0-9a-f]{4,}\*/", line) and " NOP" not in line)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--keep", help="keep the objects under this directory")
    ap.add_argument("--table", action="store_true", help="print the per-kernel markdown table")
    a = ap.parse_args()
    work = pathlib.Path(a.keep) if a.keep else pathlib.Path(tempfile.mkdtemp(prefix="sass_diff."))
    work.mkdir(parents=True, exist_ok=True)
    gen = work / "gen"
    gen.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-I", str(REPO / "tools/prepare_recipe_kernel.py"),
                    str(RECIPE / "kernels/xmoe_do_i8/dof_gemm.cu"), str(gen / "diffbot_device.cuh")], check=True)
    sides = {}
    for label, rev in (("base", a.base), ("head", None)):
        root = tree_of(rev, work / f"{label}-src")
        out = work / label
        out.mkdir(exist_ok=True)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.jobs) as pool:
            objs = list(pool.map(lambda u: compile_unit(root, u, out, gen), UNITS))
        sides[label] = {u: sass_functions(o) for u, o in zip(UNITS, objs)}
    rc = 0
    rows = []
    per_kernel = collections.OrderedDict()
    for unit in UNITS:
        base, head = sides["base"][unit], sides["head"][unit]
        names = demangle(sorted(set(base) | set(head)))
        bsig = {names[n]: n for n in base}
        hsig = {names[n]: n for n in head}
        matched = set()
        for sig, mangled in sorted(hsig.items()):
            key = base_key(sig, "(bool)0")
            pdl = base_key(sig, "(bool)1")
            if key and key in bsig:
                same = head[mangled] == base[bsig[key]]
                matched.add(key)
                kern = definition(key)
                rec = per_kernel.setdefault((unit, kern), {"plain": 0, "identical": 0, "pdl": 0, "delta": []})
                rec["plain"] += 1
                rec["identical"] += same
                rows.append((unit, key, "identical" if same else "DIFFERS",
                             instructions(base[bsig[key]]), instructions(head[mangled])))
                if not same:
                    rc = 1
            elif pdl and pdl in bsig:
                kern = definition(pdl)
                rec = per_kernel.setdefault((unit, kern), {"plain": 0, "identical": 0, "pdl": 0, "delta": []})
                rec["pdl"] += 1
                rec["delta"].append(instructions(head[mangled]) - instructions(base[bsig[pdl]]))
            elif sig in bsig:
                matched.add(sig)
                if head[mangled] != base[bsig[sig]]:
                    rows.append((unit, sig, "DIFFERS (unconverted)", instructions(base[bsig[sig]]),
                                 instructions(head[mangled])))
                    rc = 1
            elif "pdl_select_marker" not in sig:
                rows.append((unit, sig, "new in head", 0, instructions(head[mangled])))
        for sig in sorted(set(bsig) - matched):
            rows.append((unit, sig, "MISSING in head", instructions(base[bsig[sig]]), 0))
            rc = 1
    unconverted = sum(len(set(sides["base"][u])) for u in UNITS) - sum(r["plain"] for r in per_kernel.values())
    for unit, sig, verdict, nb, nh in rows:
        if verdict != "identical":
            print(f"{unit}: {sig}: {verdict} ({nb} -> {nh} instructions)")
    total = sum(r["plain"] for r in per_kernel.values())
    same = sum(r["identical"] for r in per_kernel.values())
    whole = sum(r["plain"] == r["identical"] for r in per_kernel.values())
    print(f"converted kernels: {len(per_kernel)} definitions, {whole} with every plain instantiation identical; "
          f"plain instantiations identical: {same} / {total}; "
          f"PDL instantiations: {sum(r['pdl'] for r in per_kernel.values())}; "
          f"other functions compared: {unconverted} (differences listed above)")
    if a.table:
        print("\n| TU | Kernel | Plain instantiations identical | PDL instantiations: extra instructions |")
        print("|---|---|---|---|")
        for (unit, kern), r in per_kernel.items():
            d = r["delta"]
            span = f"+{min(d)}" if d and min(d) == max(d) else (f"+{min(d)} to +{max(d)}" if d else "-")
            print(f"| {unit} | `{kern}` | {r['identical']} / {r['plain']} | {span} |")
    return rc


if __name__ == "__main__":
    sys.exit(main())
