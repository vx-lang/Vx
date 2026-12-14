#!/usr/bin/env python3
"""Sort the borrow tests of rustc into groups, and write the list as a TSV file.

    python3 -I scripts/tools/borrow_check_vs_rust/sort_rustc_tests.py RUST_UI_DIR OUT_TSV

RUST_UI_DIR is tests/ui of a rust-lang/rust checkout. The script reads every .rs file under
borrowck/ and nll/ as text. It never runs them.

Groups:
  shared         the program uses only things Vx has
  needs-feature  the program needs something Vx does not have, such as trait objects
  annotations    the test is about lifetime annotations
  not-borrowck   the test checks something other than a borrow error
"""
import os
import re
import sys

# Codes that the borrow checker of Rust gives.
BORROW_CODES = {
    "E0373", "E0381", "E0382", "E0383", "E0384", "E0499", "E0500", "E0501", "E0502", "E0503",
    "E0504", "E0505", "E0506", "E0507", "E0508", "E0509", "E0510", "E0515", "E0521", "E0524",
    "E0594", "E0596", "E0597", "E0626", "E0712", "E0713", "E0716", "E0793",
}
# Codes about lifetime annotations and lifetime bounds.
ANNOTATION_CODES = {
    "E0106", "E0261", "E0262", "E0263", "E0309", "E0310", "E0311", "E0477", "E0478", "E0491",
    "E0495", "E0581", "E0582", "E0621", "E0623", "E0700", "E0759", "E0772",
}
# Error messages without a code that are about lifetimes.
LIFETIME_MESSAGES = (
    "lifetime may not live long enough",
    "borrowed data escapes",
    "explicit lifetime required",
    "hidden type for",
    "captured variable cannot escape",
    "does not live long enough",  # only counts when no code is given with it
    "higher-ranked lifetime error",
    "implementation of `",
)

# (regex, reason). The first one that matches gives the reason.
FEATURES = [
    (r"#!\[feature", "uses an unstable #![feature]"),
    (r"compile-flags:.*-Z\s*polonius", "needs the Polonius checker (-Zpolonius)"),
    (r"\bdyn\b|\bBox<\s*Fn|&\s*Fn(Mut|Once)?\(", "uses trait objects"),
    (r"\b(async|await)\b", "uses async"),
    (r"\b(Rc|Arc|RefCell|Cell|Mutex|RwLock)\b", "uses Rc, RefCell, Cell or a lock"),
    (r"\bunsafe\b|\*const\b|\*mut\b|&raw\b|addr_of", "uses unsafe code or raw pointers"),
    (r"\bthread::|std::thread", "uses threads"),
    (r"\bmacro_rules!", "defines a macro"),
    (r"\bstatic\s+(mut\s+)?[A-Z_]", "uses a static item"),
    (r"'static\b", "uses 'static"),
    (r"\bbox\b", "uses box patterns"),
    (r"\bimpl\b[^{]*\b(Deref|DerefMut|Index|IndexMut|Add|AddAssign|Sub|Mul|Neg|Not|Iterator|IntoIterator|Fn|FnMut|FnOnce|Copy|Clone|Default|PartialEq|Eq|Ord|PartialOrd)\b[^{]*\bfor\b", "overloads an operator or a standard trait"),
    (r"\btrait\b[^{]*\btype\b|\btype\s+\w+\s*[;:=]", "uses associated types or type aliases"),
    (r"\b(Fn|FnMut|FnOnce)\b", "uses closure traits (Fn, FnMut, FnOnce)"),
    (r"&\s*(mut\s+)?\[|\[\s*\w+\s*;\s*\w+\s*\]|\[\s*\.\.\s*\]|\.\.\s*\]|\[[^\]]*\.\.[^\]]*\]", "uses arrays or slices"),
    (r"\bref\s+(mut\s+)?\w+", "uses ref patterns"),
    (r"\bimpl\s+\w+\s*$|->\s*impl\b|:\s*impl\b", "uses impl Trait"),
    (r"\bwhere\b|<\s*\w+\s*:\s*\w", "uses generics with bounds"),
    (r"\b(HashMap|BTreeMap|HashSet|VecDeque|PhantomData|ManuallyDrop|MaybeUninit|Pin)\b", "uses a library type Vx lacks"),
    (r"\bmem::take\b", "uses std::mem::take"),
    (r"\bunion\b", "uses a union"),
    (r"\byield\b|#\[coroutine\]", "uses coroutines"),
    (r"\bextern\b", "uses extern"),
    (r"\bconst\s+fn\b|\bconst\s+[A-Z_]+\s*:", "uses constants or const fn"),
    (r"&str\b|\.as_str\(|\bchars\(", "uses str"),
    (r"\bIterator\b|\.iter_mut\(|\.into_iter\(", "uses iterator traits"),
    (r"\bderive\([^)]*\bCopy\b", "derives Copy for a struct"),
    (r"\bmove\s*\|", "uses move closures"),
]


def lifetime_names(text):
    """The lifetime names in the program. Loop labels and char literals are left out."""
    names = set()
    for m in re.finditer(r"'([A-Za-z_]\w*)\b(?!')", text):
        after = text[m.end():m.end() + 12]
        before = text[max(0, m.start() - 10):m.start()]
        if re.match(r"\s*:\s*(loop|while|for|\{)", after):
            continue
        if re.search(r"(break|continue)\s*$", before):
            continue
        names.add(m.group(1))
    return names


def strip_comments(text):
    return re.sub(r"//[^\n]*", "", text)


def classify(rel, path):
    raw = open(path, encoding="utf-8", errors="replace").read()
    code = strip_comments(raw)
    directives = re.findall(r"^//@\s*(.*)$", raw, re.M)
    # Codes from the //~ lines, and from every .stderr file of the test.
    ann_lines = re.findall(r"//~[\^|v]*\s*(ERROR|WARN|NOTE|HELP)?(.*)$", raw, re.M)
    ann_codes = set()
    has_error_ann = False
    for kind, rest in ann_lines:
        if kind == "ERROR":
            has_error_ann = True
        ann_codes |= set(re.findall(r"E\d{4}", rest))
    stem = path[:-3]
    stderr_text = ""
    d = os.path.dirname(path)
    base = os.path.basename(stem)
    for f in os.listdir(d):
        if f.startswith(base + ".") and f.endswith(".stderr"):
            stderr_text += open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
    stderr_codes = set(re.findall(r"^error\[(E\d{4})\]", stderr_text, re.M))
    nocode_errors = re.findall(r"^error: (.*)$", stderr_text, re.M)
    nocode_errors = [e for e in nocode_errors if not e.startswith("aborting")]
    codes = ann_codes | stderr_codes
    kinds = [d.split(":")[0].strip() for d in directives]

    if codes:
        expect = ",".join(sorted(codes))
    elif "run-pass" in kinds:
        expect = "none (run-pass)"
    elif "check-pass" in kinds or "build-pass" in kinds:
        expect = "none (check-pass)"
    elif has_error_ann or nocode_errors:
        expect = "error without a code"
    else:
        expect = "none"
    if nocode_errors and codes:
        expect += " +error without a code"

    def out(group, reason):
        return rel, expect, group, reason

    # Not about borrow checking.
    if "/auxiliary/" in "/" + rel:
        return out("not-borrowck", "a helper file that other tests load")
    if "revisions" in kinds:
        return out("not-borrowck", "has //@ revisions")
    if "run-pass" in kinds:
        return out("not-borrowck", "a run-pass test of run-time behaviour")
    if "known-bug" in kinds:
        return out("not-borrowck", "records a known rustc bug")
    if rel.startswith("borrowck/suggestions/") or "run-rustfix" in kinds:
        return out("not-borrowck", "tests the wording of a suggested fix")
    if any("-Z" in d and "polonius" not in d for d in directives if d.startswith("compile-flags")):
        return out("not-borrowck", "tests a rustc debug flag (-Z)")
    if re.search(r"#\[rustc_\w+", raw):
        return out("not-borrowck", "uses a rustc-internal test attribute")
    if codes and not (codes & BORROW_CODES) and not (codes & ANNOTATION_CODES):
        return out("not-borrowck", "the expected errors are not borrow errors")

    # About lifetime annotations.
    if codes & ANNOTATION_CODES:
        return out("annotations", "expects a lifetime-annotation error")
    if not codes and any(m in e for e in nocode_errors for m in LIFETIME_MESSAGES):
        return out("annotations", "expects a lifetime error that has no code")
    names = lifetime_names(code) - {"static"}
    if names and re.search(r"'\w+\s*:\s*'|\w\s*:\s*'\w|for\s*<\s*'", code):
        return out("annotations", "uses lifetime bounds")
    if names and not (codes & BORROW_CODES):
        return out("annotations", "uses named lifetimes")

    for pattern, reason in FEATURES:
        if re.search(pattern, code, re.M):
            return out("needs-feature", reason)
    if not codes and not ("check-pass" in kinds or "build-pass" in kinds):
        if nocode_errors or has_error_ann:
            return out("annotations", "expects a lifetime error that has no code")
    reason = "uses only locals, references, structs, enums, Vec, functions, closures and loops"
    if names:
        reason += "; its named lifetimes are not part of the problem"
    return out("shared", reason)


def main(argv):
    ui, out_path = argv
    rows = []
    for top in ("borrowck", "nll"):
        for dirpath, _, files in os.walk(os.path.join(ui, top)):
            for f in sorted(files):
                if f.endswith(".rs"):
                    path = os.path.join(dirpath, f)
                    rows.append(classify(os.path.relpath(path, ui), path))
    rows.sort()
    with open(out_path, "w", encoding="utf-8") as o:
        o.write("path\texpected codes\tgroup\treason\n")
        for r in rows:
            o.write("\t".join(r) + "\n")
    counts = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    print(len(rows), "files")
    for g in ("shared", "needs-feature", "annotations", "not-borrowck"):
        print(f"  {g}: {counts.get(g, 0)}")


if __name__ == "__main__":
    main(sys.argv[1:])
