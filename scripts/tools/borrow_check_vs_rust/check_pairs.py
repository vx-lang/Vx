#!/usr/bin/env python3
"""Check pairs of programs, name.rs and name.vx, against what the .vx header records.

    python3 scripts/tools/borrow_check_vs_rust/check_pairs.py DIR [--vxc PATH] [--only NAME]

The header of name.vx is a block of // comments at the top. It must have:

    // RUST: accepts            or  // RUST: E0502      (one or more codes, comma separated)
    // VX: accepts              or  // VX: E4003
    // DIFFERS: <reason>        only when the two results do not agree under the map below

The checker runs `rustc --emit=metadata` (the borrow checker of Rust runs, no code is made)
and `vxc --action print-ast` (Vx parses and checks, no code is made). It prints one line per
pair and exits 1 when a pair does not match its header.
"""
import concurrent.futures
import os
import re
import subprocess
import sys
import tempfile

# The root of the repository: this file is in scripts/tools/borrow_check_vs_rust/.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Rust code -> the Vx codes that mean the same rule.
CODE_MAP = {
    "E0382": {"E4001"},
    "E0503": {"E4002", "E4004"},
    "E0502": {"E4002", "E4003", "E4004"},
    "E0499": {"E4004"},
    "E0597": {"E4005"},
    "E0515": {"E4005"},
    "E0373": {"E4005"},
    "E0594": {"E4006"},
    "E0596": {"E4006", "E4010"},
    "E0505": {"E4007"},
    "E0507": {"E4008"},
    "E0506": {"E4002", "E4009"},
    "E0384": {"E4010"},
}


def header(path):
    fields = {}
    for line in open(path, encoding="utf-8"):
        if not line.startswith("//"):
            break
        m = re.match(r"//\s*(RUST|VX|DIFFERS):\s*(.*\S)", line)
        if m:
            fields[m.group(1)] = m.group(2)
    return fields


def codes(text):
    return set(re.findall(r"E\d{4}", text))


def run_rustc(path, out_dir):
    r = subprocess.run(
        ["rustc", "--edition", "2021", "--crate-type", "lib", "--emit=metadata",
         "--out-dir", out_dir, "-A", "warnings", path],
        capture_output=True, text=True)
    if r.returncode == 0:
        return "accepts", set()
    found = set(re.findall(r"^error\[(E\d{4})\]", r.stderr, re.M))
    return ("refuses" if found else "error-without-code"), found


def run_vxc(vxc, path):
    r = subprocess.run([vxc, path, "--action", "print-ast"],
                       capture_output=True, text=True)
    found = set(re.findall(r"^Error\[(E\d{4})\]", r.stdout + r.stderr, re.M))
    if r.returncode == 0 and not found:
        return "accepts", set()
    return ("refuses" if found else "error-without-code"), found


def check(name, d, vxc):
    vx, rs = os.path.join(d, name + ".vx"), os.path.join(d, name + ".rs")
    if not os.path.exists(rs):
        return name, [f"{name}.rs is missing"], ""
    h = header(vx)
    problems = []
    for key in ("RUST", "VX"):
        if key not in h:
            problems.append(f"no `// {key}:` line")
    if problems:
        return name, problems, ""
    with tempfile.TemporaryDirectory() as out:
        r_kind, r_codes = run_rustc(rs, out)
    v_kind, v_codes = run_vxc(vxc, vx)
    seen = f"rust={r_kind}{sorted(r_codes) if r_codes else ''} vx={v_kind}{sorted(v_codes) if v_codes else ''}"
    for key, kind, found in (("RUST", r_kind, r_codes), ("VX", v_kind, v_codes)):
        want = h[key]
        if want == "accepts":
            if kind != "accepts":
                problems.append(f"{key} says accepts, got {kind} {sorted(found)}")
        else:
            missing = codes(want) - found
            if kind == "accepts":
                problems.append(f"{key} says {want}, but it accepts")
            elif missing:
                problems.append(f"{key} says {want}, got {sorted(found)}")
    # Agreement under the map.
    r_acc, v_acc = h["RUST"] == "accepts", h["VX"] == "accepts"
    if r_acc and v_acc:
        agree = True
    elif r_acc != v_acc:
        agree = False
    else:
        mapped = set().union(*(CODE_MAP.get(c, set()) for c in codes(h["RUST"])))
        agree = bool(mapped & codes(h["VX"]))
    if not agree and "DIFFERS" not in h:
        problems.append("the results differ, and there is no `// DIFFERS:` line")
    if agree and "DIFFERS" in h:
        problems.append("the results agree, but a `// DIFFERS:` line is left")
    return name, problems, seen


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    d = argv[0]
    vxc = os.path.join(REPO, "target", "debug", "vxc")
    only = None
    if "--vxc" in argv:
        vxc = argv[argv.index("--vxc") + 1]
    if "--only" in argv:
        only = argv[argv.index("--only") + 1]
    names = sorted(f[:-3] for f in os.listdir(d) if f.endswith(".vx"))
    if only:
        names = [n for n in names if n == only]
    orphans = sorted(f[:-3] for f in os.listdir(d) if f.endswith(".rs") and f[:-3] not in names)
    bad = 0
    jobs = max(1, (os.cpu_count() or 4) - 2)
    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for name, problems, seen in ex.map(lambda n: check(n, d, vxc), names):
            status = "ok  " if not problems else "FAIL"
            print(f"{status} {name}: {seen}")
            for p in problems:
                print(f"       {p}")
            bad += bool(problems)
    for o in orphans:
        if not only:
            print(f"FAIL {o}: {o}.vx is missing")
            bad += 1
    print(f"{len(names)} pairs, {bad} do not match")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
