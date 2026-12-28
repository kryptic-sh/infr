#!/usr/bin/env python3
"""Score a GPU tolerance-gate log by the rule for phases that mix data types.

    python3 scripts/score-gate-log.py <log>

A phase whose Linears mix data types is held to the strictest bound among their types: per
metric, max(multiple x the emulated reference's offset, floor of the finest type). Every other
phase keeps the class the log gives it. The gate applies the same rule and names each mix after
the phase lines: such a line's class is checked against this script's, and that run's routing,
which the gate judged per phase, is read from its verdict. Known-defect entries are not applied, and run-level
checks (top-1 vacuity) stay the harness's. A model the harness skipped is listed, and is outside
the verdict.

Exit status:
0  every shadow verdict in the log passes, and nothing shows that evidence is missing
1  a phase or a prompt's routing fails, or a prompt was not emulated
2  no verdict can be given (never read as a pass): nothing to score, a line that should parse
   does not, a block is incomplete, a run has a precision block and no verdict, a test was
   aborted, not run or left without its result, a nextest run has no `Summary`, a test failed
   though nothing in it fails here, or a phase or routing is undecided (the log does not hold
   what decides it). 2 wins over 1.

A prompt its case leaves out of the emulation (`shadow: LEFT_OUT`) is listed and not scored: it
is neither a pass nor a prompt that was not emulated.

A run without a verdict whose test then passed was scored against its table only; it is listed,
and is not missing evidence.

The log is that of one run of the short-prompt gate, start to end: an interrupted run stays in
it, and a deep or `INFR_TOL_HEAD=last` run has no `first` line to score.
"""

import math
import re
import sys

# The numbers below copy crates/infr-llama/src/tolerance/shadow/bounds.rs.
KL_MULTIPLE = 2.5  # SHADOW_KL_MULTIPLE
# SHADOW_FLOORS: class -> (kl_max, kl_mean, near_tie) for first, prefill, decode.
FLOORS = {
    "F32": ((5e-5, 1e-5, 0.25),) * 3,
    "F16-operand": ((1e-4, 2e-5, 0.25),) * 3,
    "BF16-operand": ((1e-3, 2e-4, 1.0),) * 3,
    "KV8": ((1e-3, 5e-4, 1.0), (5e-3, 1e-3, 1.0), (5e-3, 1e-3, 1.0)),
    "Int8": ((1e-2, 5e-3, 1.5), (1e-2, 2e-3, 1.5), (1e-2, 2e-3, 1.5)),
    "FP8": ((1e-2, 5e-3, 1.5), (1e-2, 2e-3, 1.5), (1e-2, 2e-3, 1.5)),
}
# route_near_tie_share of the same rows, which every phase of a class shares.
ROUTE_SHARE = {
    "F32": 0.10,
    "F16-operand": 0.25,
    "BF16-operand": 0.50,
    "KV8": 0.50,
    "Int8": 0.50,
    "FP8": 0.50,
}
PHASES = ("first", "prefill", "decode")
# Finest first (`MathClass` in crates/infr-core/src/precision/descriptor.rs).
MATH = ("F32", "F16-operand", "BF16-operand", "Int8", "FP8")
FLOAT_KV = {"F32", "F16", "Bf16", "none"}

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PRECISION = re.compile(r"^\s*(?P<label>.+ prompt \d+.*), precision:$")
MATH_LINE = re.compile(r"^\s*(prefill|decode|denoise): (.*)$")
MATH_FIELDS = re.compile(r"^(?P<head>[^;]*);.*?\blinear (?P<linear>[^;]*);.*\bKV (?P<kv>[^;]*)")
HEADER = re.compile(
    r"^\s*(?P<label>(?P<model>\S+) (?P<config>\S+) \([^)]*\) prompt (?P<prompt>\d+)[^,]*), "
    r"shadow: (?P<verdict>PASS|FAIL|NOT_EMULATED|LEFT_OUT)\b"
)
PHASE_START = re.compile(r"^\s*(first|prefill|decode)\s+\[")
PHASE = re.compile(
    r"^\s*(?P<phase>first|prefill|decode)\s+\[(?P<cls>[\w-]+)\] kl_max=(?P<kl_max>\S+) "
    r"\(pos \d+, offset=(?P<off_max>[^\s,]+), bound=(?P<bound_max>[^\s,]+), "
    r"floor=(?P<floor>[^\s)]+)\)(?: floor_rows: .*?)? kl_mean=(?P<kl_mean>\S+) "
    r"\(offset=(?P<off_mean>[^\s,]+), bound=(?P<bound_mean>[^\s)]+)\) top1=\d+/\d+ "
    r"\(near=(?P<near>[^\s,]+), widest=(?P<widest>[^\s)]+)\) mixed=(?P<mixed>true|false)$"
)
# Two near ties where the prefill's and the decode's positions take different shares.
ROUTING = re.compile(
    r"^\s*routing\s+flips=\d+ misses=\d+/\d+ \(near=([^\s,]+)"
    r"(?: before position \d+, [^\s,]+ from it)?, widest=(\S+)\)$"
)
MIX = re.compile(r"^\s*(prefill|decode) \[([\w-]+)\]: mixed Linear data types \(")
FAIL = re.compile(
    r"^\s*FAIL: (?:(?P<routing>routing: )|(?P<phase>first|prefill|decode) \[[\w-]+\]: "
    r"(?P<kind>kl_max |kl_mean |\d+ top-1 |mixed Linear |invalid emulated offset ))"
)
# A failure or phase line that no other pattern accepted is damaged, not noise.
DAMAGED = re.compile(r"FAIL: (first|prefill|decode|routing)\b|\] kl_max=")
# nextest's and libtest's marks of a test that did not finish.
ABORTED = re.compile(r"^\s*(?:SIG[A-Z]+|TIMEOUT|ABORT)\s+\[.*\s(\S+)$|(\(test aborted with .*\))")
NOT_RUN = re.compile(r"\btests? (?:was|were) not run\b")
# What opens a test run and what must then close it: nextest's lines, and libtest's own. nextest
# prints a test's output once it has finished, so a log cut between two tests shows only here.
OPENS = {
    "Starting": re.compile(r"^\s*Starting \d+ tests? across "),
    "running": re.compile(r"^\s*running \d+ tests?$"),
}
NEXTEST_END = re.compile(r"^\s*Summary \[")
TEST_FAILED = re.compile(r"^\s*test (\S+) \.\.\. FAILED$")
TEST_RESULT = re.compile(r"^\s*test result: (ok|FAILED)\b")


class Unparsed(Exception):
    pass


def number(text):
    try:
        return float(text)
    except ValueError:
        raise Unparsed(f"not a number: {text!r}") from None


def math_line(text):
    """One phase of a precision block: (Linear types, KV quantized, mixed, routed), or None for
    a phase that ran nothing."""
    if text == "no tagged op":
        return None
    m = MATH_FIELDS.match(text)
    if not m:
        raise Unparsed("precision line")
    types = [] if m["linear"] == "none" else m["linear"].split()
    for t in types:
        if t.split("/")[0] not in MATH:
            raise Unparsed(f"unknown data type {t!r}")
    quant = any(d not in FLOAT_KV for d in m["kv"].split())
    return (types, quant, m["head"].endswith(" MIXED"), "; router " in text)


def expected_phases(math_of_run):
    """The phases a run with this precision block is scored on."""
    if set(math_of_run) != {"prefill", "decode"}:
        raise Unparsed("the precision block lacks a phase")
    return list(PHASES if math_of_run["prefill"] else PHASES[2:])


def parse(lines):
    """The shadow blocks of a log, and what else in it bears on the verdict."""
    blocks, runs, latest = [], [], {}
    log = {"unparsed": [], "aborted": [], "not run": [], "skipped": [], "table only": []}
    log.update({"failed tests": [], "no result": []})
    label = block = None
    # The test run the lines belong to, which its `test result:` line ends.
    segment, names = 0, []
    # The line that opened each kind of test run not yet closed.
    opened = {}
    for n, line in enumerate(lines, 1):
        try:
            if m := PRECISION.match(line):
                label, block = m["label"], None
                run = dict(label=label, line=n, math={}, verdict=False, result=None)
                latest[label] = run
                runs.append(run)
            elif m := HEADER.match(line):
                label = None
                run = latest.get(m["label"])
                if run:
                    run["verdict"] = True
                block = dict(m.groupdict(), line=n, math=run and run["math"], phases=[])
                block.update(fails=[], mixes={}, routing=None, text=[line], segment=segment)
                blocks.append(block)
            elif ", shadow:" in line:
                raise Unparsed("shadow header")
            elif label and (m := MATH_LINE.match(line)):
                if m[1] == "denoise":
                    raise Unparsed("a canvas phase, which this script does not score")
                latest[label]["math"][m[1]] = math_line(m[2])
            elif block and (m := PHASE.match(line)):
                row = {k: v if k in ("phase", "cls", "mixed", "floor") else number(v)
                       for k, v in m.groupdict().items()}
                row["mixed"] = m["mixed"] == "true"
                row["floor"] = None if m["floor"] == "n/a" else number(m["floor"])
                block["phases"].append(row)
                block["text"].append(line)
            elif block and (m := MIX.match(line)):
                block["mixes"][m[1]] = m[2]
                block["text"].append(line)
            elif block and line.lstrip().startswith("routing "):
                if not (m := ROUTING.match(line)):
                    raise Unparsed("routing line")
                block["routing"] = (number(m[1]), number(m[2]))
                block["text"].append(line)
            elif block and (m := FAIL.match(line)):
                block["fails"].append(m)
                block["text"].append(line)
            elif PHASE_START.match(line) or DAMAGED.search(line):
                raise Unparsed("phase or FAIL line that is damaged or outside a shadow block")
            elif m := ABORTED.search(line):
                log["aborted"].append(m[1] or m[2])
            elif NOT_RUN.search(line):
                log["not run"].append(line.strip())
            elif line.lstrip().startswith("skip:"):
                log["skipped"].append(line.strip())
            elif kind := next((k for k, pattern in OPENS.items() if pattern.match(line)), None):
                if kind in opened:
                    log["no result"].append(opened[kind])
                opened[kind] = f"{kind} at line {n}"
            elif NEXTEST_END.match(line):
                opened.pop("Starting", None)
            elif m := TEST_FAILED.match(line):
                names.append(m[1])
            elif m := TEST_RESULT.match(line):
                for run in runs:
                    run["result"] = run["result"] or m[1]
                if m[1] == "FAILED":
                    log["failed tests"].append((segment, ", ".join(names) or f"line {n}"))
                segment, names = segment + 1, []
                opened.pop("running", None)
                label = block = None
            elif not line.strip():
                block = None
        except Unparsed as e:
            log["unparsed"].append(f"line {n}: {e}: {line.strip()}")
    log["no result"] += opened.values()
    for run in runs:
        if run["verdict"]:
            continue
        # A run that cannot be scored fails its test.
        if run["result"] == "ok":
            log["table only"].append(run["label"])
        else:
            log["unparsed"].append(f"line {run['line']}: no verdict for {run['label']}")
    return blocks, log


def check_block(block):
    """Refuse a verdict whose block is not whole."""
    if block["verdict"] in ("NOT_EMULATED", "LEFT_OUT"):
        return
    if not block["math"]:
        raise Unparsed("no precision block")
    want = expected_phases(block["math"])
    got = [row["phase"] for row in block["phases"]]
    if got != want:
        raise Unparsed(f"phase lines {got}, the precision block implies {want}")
    if (block["verdict"] == "FAIL") != bool(block["fails"]):
        raise Unparsed(f"a {block['verdict']} verdict with {len(block['fails'])} FAIL lines")
    if any(m and m[3] for m in block["math"].values()) and not block["routing"]:
        raise Unparsed("a routed model without a routing line")


def limit(offset, floor):
    if math.isfinite(offset) and offset >= 0:
        return max(offset * KL_MULTIPLE, floor)
    return floor


def same(a, b):
    # The log prints bounds to five significant digits.
    return math.isclose(a, b, rel_tol=1e-3)


def quantized(math_of_run, side):
    """Whether a phase reads a quantized KV cache; the decode reads the prefill's too."""
    prefill = math_of_run["prefill"]
    return math_of_run[side][1] or bool(side == "decode" and prefill and prefill[1])


def mixed_class(math_of_run, side):
    """The class a mixed phase is held to: its finest type, then the KV rule."""
    cls = min((t.split("/")[0] for t in math_of_run[side][0]), key=MATH.index)
    if quantized(math_of_run, side) and cls not in ("Int8", "FP8"):
        return "KV8"
    return cls


def score(block, row):
    """(types text, class held to, bounds, failures, undecided) of one phase line."""
    phase = row["phase"]
    side = "decode" if phase == "decode" else "prefill"
    types, _, mixed, _ = block["math"][side]
    if mixed != row["mixed"]:
        raise Unparsed(f"{phase}: precision block and phase line disagree on mixed")
    cls = mixed_class(block["math"], side) if mixed else row["cls"]
    if cls not in FLOORS:
        raise Unparsed(f"unknown class {cls!r}")
    if side in block["mixes"] and block["mixes"][side] != cls:
        raise Unparsed(f"{phase}: the gate held the mix to {block['mixes'][side]}, not {cls}")
    floor_max, floor_mean, near = FLOORS[cls][PHASES.index(phase)]
    bound_max = limit(row["off_max"], floor_max)
    bound_mean = limit(row["off_mean"], floor_mean)
    # An unmixed phase is bounded as the harness bounded it, so a difference means the numbers
    # above have gone stale.
    if not mixed and not (
        same(bound_max, row["bound_max"])
        and same(bound_mean, row["bound_mean"])
        and near == row["near"]
    ):
        raise Unparsed(f"{phase}: the log's {cls} bounds differ from this script's")

    fails, undecided = [], []
    for name in ("off_max", "off_mean"):
        if not (math.isfinite(row[name]) and row[name] >= 0):
            fails.append(f"invalid emulated offset {row[name]}")
    kl_max, floor = row["kl_max"], row["floor"]
    # Order floor: the harness raises a row's limit to it, but never lowers the bound.
    if not (math.isfinite(kl_max) and kl_max <= bound_max):
        if not (floor is not None and math.isfinite(floor) and kl_max <= floor):
            fails.append("kl_max")
        elif bound_max < row["bound_max"] and not same(bound_max, row["bound_max"]):
            # The log gives the worst row's floor only, and the harness judged the others at a
            # looser bound.
            undecided.append(f"kl_max under the order floor {floor:.4e}, other rows unknown")
    if not (math.isfinite(row["kl_mean"]) and row["kl_mean"] <= bound_mean):
        fails.append("kl_mean")
    # `widest` covers every top-1 disagreement, near ties included.
    if not row["widest"] <= near:
        fails.append("top-1")
    elif row["widest"] == near < row["near"]:
        undecided.append("widest top-1 miss prints equal to the near tie")
    # What the harness failed at its own limits fails here: these are never looser. Only the
    # rule this script replaces is left out.
    for f in block["fails"]:
        kind = f["kind"] and f["kind"].strip()
        if f["phase"] == phase and kind != "mixed Linear":
            fails.append(f"logged {kind} FAIL")
    shown = " ".join(types) or "none"
    shown += " (mixed)" if mixed else ""
    shown += ", quantized KV" if quantized(block["math"], side) else ""
    return shown, cls, (bound_max, bound_mean, near), fails, undecided


def score_routing(block):
    """"FAIL", "undecided" or None for a block's routing."""
    if any(f["routing"] for f in block["fails"]):
        return "FAIL"
    mixed = [side for side, m in block["math"].items() if m and m[2]]
    if block["mixes"] or not (mixed and block["routing"]):
        return None
    near, widest = block["routing"]
    # The logged near tie is that of the run's coarsest class, which the decode line names. A
    # mixed phase has its finest type's, and the log does not say which phase flipped.
    share = min(ROUTE_SHARE[mixed_class(block["math"], side)] for side in mixed)
    strict = near * share / ROUTE_SHARE[block["phases"][-1]["cls"]]
    return None if widest <= strict else "undecided"


def report(blocks, log, out):
    seen, models = {}, set()
    # The test runs in which something here fails or is undecided.
    accounted = set()
    count = dict.fromkeys(("pass", "fail", "undecided", "mixed", "mixed fail"), 0)
    floor_only = refused = 0
    routing = {"FAIL": 0, "undecided": 0}
    for block in blocks:
        # A runner can print one test's output twice.
        key = (tuple(block["text"]), str(block["math"]), block["verdict"])
        if key in seen:
            if seen[key]:
                accounted.add(block["segment"])
            continue
        seen[key] = False
        name = f"{block['model']} {block['config']} prompt {block['prompt']}"
        try:
            check_block(block)
            if block["verdict"] == "NOT_EMULATED":
                refused += 1
                seen[key] = True
                accounted.add(block["segment"])
                out.write(f"{name}: NOT_EMULATED\n")
                continue
            if block["verdict"] == "LEFT_OUT":
                out.write(f"{name}: left out of the emulation by its case, not scored\n")
                continue
            scored = [(row, score(block, row)) for row in block["phases"]]
            flips = score_routing(block)
        except (Unparsed, KeyError, ValueError) as e:
            log["unparsed"].append(f"line {block['line']}: {name}: {e}")
            continue
        for row, (types, cls, (bmax, bmean, near), fails, undecided) in scored:
            models.add(block["model"])
            result = "FAIL" if fails else "undecided" if undecided else "pass"
            count[result.lower()] += 1
            if row["mixed"]:
                count["mixed"] += 1
                count["mixed fail"] += bool(fails)
            floored = result == "pass" and not row["kl_max"] <= bmax
            floor_only += floored
            notes = undecided + ([f"by the order floor {row['floor']:.4e}"] if floored else [])
            out.write(
                f"{name} {row['phase']}: {types}; bound {cls} kl_max {bmax:.4e} "
                f"kl_mean {bmean:.4e} near {near:.2f}; measured kl_max {row['kl_max']:.4e} "
                f"kl_mean {row['kl_mean']:.4e} widest {row['widest']:.3f}; {result}"
                + (f": {', '.join(fails)}" if fails else "")
                + "".join(f" [{x}]" for x in notes)
                + "\n"
            )
        if flips or any(fails or undecided for _, (*_, fails, undecided) in scored):
            seen[key] = True
            accounted.add(block["segment"])
        if flips:
            routing[flips] += 1
            out.write(f"{name} routing: {flips}, widest {block['routing']}\n")

    total = count["pass"] + count["fail"] + count["undecided"]
    unexplained = [name for segment, name in log["failed tests"] if segment not in accounted]
    for what in ("aborted", "not run", "no result", "skipped", "table only"):
        for item in dict.fromkeys(log[what]):
            out.write(f"{what}: {item}\n")
    for name in unexplained:
        out.write(f"failed, with nothing that fails here: {name}\n")
    out.write(
        f"\n{total} phases scored: {count['pass']} pass, {count['fail']} fail, "
        f"{count['undecided']} undecided; {count['mixed']} mixed, {count['mixed fail']} of them "
        f"fail; {floor_only} pass only by the order floor\n"
        f"models: {', '.join(sorted(models)) or 'none'}\n"
    )
    # (exit status, how many, of what): the status is the highest of those found.
    causes = (
        (2, int(not total), "log with no phase scored"),
        (2, len(log["unparsed"]), "lines or blocks unparsed or incomplete"),
        (2, len(set(log["aborted"])), "marks of an aborted test"),
        (2, len(set(log["not run"])), "notices of tests not run"),
        (2, len(log["no result"]), "test runs without a result"),
        (2, len(unexplained), "failed tests with nothing that fails here"),
        (2, count["undecided"] + routing["undecided"], "phases or routings undecided"),
        (1, count["fail"] + routing["FAIL"], "phases or routings failed"),
        (1, refused, "prompts not emulated"),
    )
    status = 0
    for code, n, what in causes:
        if n:
            out.write(f"exit {code}: {n} {what}\n")
            status = max(status, code)
    return status


def main(argv):
    if len(argv) != 2:
        sys.stderr.write("usage: score-gate-log.py <log>\n")
        return 2
    try:
        with open(argv[1], encoding="utf-8", errors="replace") as f:
            lines = [ANSI.sub("", line.rstrip("\r\n")) for line in f]
    except OSError as e:
        sys.stderr.write(f"{e}\n")
        return 2
    blocks, log = parse(lines)
    status = report(blocks, log, sys.stdout)
    for e in log["unparsed"]:
        sys.stderr.write(f"unparsed: {e}\n")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv))
