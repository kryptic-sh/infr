"""Tests of score-gate-log.py on an excerpt of a gate log: `python3 -B -m unittest
scripts/score_gate_log_test.py`. CI runs no Python, so run it when the script or the gate's
bounds or log lines change.
"""

import pathlib
import re
import runpy
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).parent
SCRIPT = HERE / "score-gate-log.py"
LOG = (HERE / "score_gate_log_test.txt").read_text(encoding="utf-8")
BOUNDS = HERE.parent / "crates/infr-llama/src/tolerance/shadow/bounds.rs"
# The Rust variant of each class name the log prints.
VARIANTS = {
    "F32": "F32",
    "F16Operand": "F16-operand",
    "Bf16Operand": "BF16-operand",
    "Kv8": "KV8",
    "Int8": "Int8",
    "Fp8": "FP8",
}


def run(log):
    """The script's run over `log`."""
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "saved"
        path.write_text(log, encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), str(path)],
            capture_output=True,
            text=True,
            check=False,
        )


def block(label):
    """The precision block and the shadow block of one run in the excerpt."""
    start = LOG.index(f"    {label}, precision:")
    verdict = LOG.index(f"    {label}, shadow:", start)
    return LOG[start : LOG.index("\n\n", verdict) + 2]


def edit(text, old, new, count=1):
    """`text` with `old` replaced, so a case cannot pass by damaging nothing."""
    assert old in text, old
    return text.replace(old, new, count)


def cut(text, lines):
    """`text` without the lines that start, after their indent, with `lines`."""
    kept = [x for x in text.split("\n") if not x.lstrip().startswith(lines)]
    assert len(kept) < len(text.split("\n")), lines
    return "\n".join(kept)


PURE = block("synthetic-f32 gpu (Float) prompt 0 (12 tokens)")
MIXED = block("bonsai2-2b gpu-ub32 (Int8) prompt 1 (34 tokens)")
MIXED_FAIL = block("bonsai2-2b gpu (Int8) prompt 0 (12 tokens)")
FLOOR = block("gemma3-1b gpu-float-nocoopmat-static (FloatNoCoopmat) prompt 2 (180 tokens)")
ROUTED = block("synthetic-moe gpu (Float) prompt 0 (12 tokens)")


def failed(text, reason):
    """A passing block turned into one the harness failed for `reason`."""
    return edit(text, "shadow: PASS", "shadow: FAIL").rstrip("\n") + f"\n      FAIL: {reason}\n\n"


# A mixed phase's worst row over its strict bound (F16-operand's) and under its order floor.
FLOORED = edit(
    edit(MIXED, "kl_max=1.5882e-5", "kl_max=1.5000e-4"), "offset=4.5575e-5", "offset=1.0000e-5"
)
# A mixed prompt on a routed model: the strict near tie is 6.25e-3, F16-operand's share over Int8's.
MIXED_ROUTED = edit(
    edit(MIXED, "181 ops by forward", "181 ops by forward; router F32"),
    "      FAIL:",
    "      routing  flips=1 misses=0/79 (near=1.2500e-2, widest=6.2000e-3)\n      FAIL:",
)
# A run without its verdict, and the lines a test runner puts around a test.
UNSCORED = PURE[: PURE.index("    synthetic-f32", 10)]
RUNNING = "    running 1 test\n"
OK = "    test result: ok. 1 passed; 0 failed\n\n"
FAILED = "    test x ... FAILED\n\n    test result: FAILED. 0 passed; 1 failed\n\n"
PANIC = "    thread 'x' (1) panicked at a.rs:1:1:\n    vkQueueSubmit: ERROR_DEVICE_LOST\n"
STARTING = "    Starting 29 tests across 1 binary (44 tests skipped)\n"
SUMMARY = "     Summary [   1.000s] 1 test run: 1 passed, 72 skipped\n"
WATCHDOG = "    FAIL: the gate still running after 3600 s: a hang; stopping the test process\n"
# A MIXED_ROUTED whose finer type is F32 on a quantized KV cache: KV8's share, Int8's too.
KV8_ROUTED = (
    MIXED_ROUTED.replace("linear F16-operand Int8/b32", "linear F32 Int8/b32")
    .replace("KV F16", "KV Q8_0")
    .replace("widest=6.2000e-3", "widest=6.3000e-3")
)

# name -> (log, exit status, what stdout says)
CASES = {
    "pure and mixed phases inside their bounds": (PURE + MIXED, 0, "6 phases scored: 6 pass"),
    "a row inside the order floor": (FLOOR, 0, "1 pass only by the order floor"),
    "a row over the order floor": (
        edit(FLOOR, "floor=1.0666e-4)", "floor=6.9000e-5)"),
        1,
        "FAIL: kl_max",
    ),
    "a mixed phase only its worst row's floor covers": (FLOORED, 2, "1 undecided"),
    "a top-1 miss over the finest near tie": (
        edit(MIXED, "widest=0.000) mixed=true", "widest=0.300) mixed=true"),
        1,
        "FAIL: top-1",
    ),
    "a top-1 miss that prints as the finest near tie": (
        edit(MIXED, "widest=0.000) mixed=true", "widest=0.250) mixed=true"),
        2,
        "1 phases or routings undecided",
    ),
    "a row the harness failed though the worst is inside its floor": (
        failed(FLOOR, "prefill [F32]: kl_max 7.8926e-5 at pos 155 over its row limit"),
        1,
        "logged kl_max FAIL",
    ),
    "a logged kl_mean failure": (
        failed(PURE, "decode [F32]: kl_mean 3.7767e-5 over shadow bound 3.7766e-5"),
        1,
        "logged kl_mean FAIL",
    ),
    "a logged top-1 failure": (
        failed(PURE, "decode [F32]: 1 top-1 disagreement(s) at positions [22]"),
        1,
        "logged 1 top-1 FAIL",
    ),
    "a logged invalid offset": (
        failed(PURE, "decode [F32]: invalid emulated offset kl_max -1e-20"),
        1,
        "logged invalid emulated offset FAIL",
    ),
    "an offset that is no number": (
        edit(PURE, "offset=1.7852e-6", "offset=NaN"),
        1,
        "invalid emulated offset",
    ),
    "a kl_max that is no number": (edit(PURE, "kl_max=1.2649e-6", "kl_max=NaN"), 1, "FAIL: kl_max"),
    "a logged routing failure": (
        failed(ROUTED, "routing: 1 flip past the near tie"),
        1,
        "routing: FAIL",
    ),
    "a mixed flip inside the strict near tie": (MIXED_ROUTED, 0, "3 pass"),
    "a mixed flip over the strict near tie": (
        edit(MIXED_ROUTED, "widest=6.2000e-3", "widest=6.3000e-3"),
        2,
        "routing: undecided",
    ),
    "a routed model without its routing line": (cut(ROUTED, "routing "), 2, ""),
    "a garbled routing line": (edit(ROUTED, "flips=0", "flips=?"), 2, ""),
    "a prompt that was not emulated": (
        PURE + "    m gpu (Int8) prompt 0 (12 tokens), shadow: NOT_EMULATED (why)\n",
        1,
        "1 prompts not emulated",
    ),
    "a prompt its case leaves out": (
        PURE + "    m gpu (Int8) prompt 1 (99 tokens), shadow: LEFT_OUT (why)\n",
        0,
        "m gpu prompt 1: left out of the emulation by its case, not scored",
    ),
    "only prompts left out": (
        "    m gpu (Int8) prompt 1 (99 tokens), shadow: LEFT_OUT (why)\n",
        2,
        "log with no phase scored",
    ),
    "output printed twice": (PURE + PURE, 0, "3 phases scored"),
    "two different runs of one name": (PURE + edit(PURE, "1.6663e-12", "1.7e-12"), 0, "6 phases"),
    "a skipped model": (PURE + "    skip: big needs memory\n", 0, "skipped: skip: big"),
    "a run scored by its table only": (PURE + UNSCORED + OK, 0, "table only: synthetic"),
    "a mixed flip on a quantized KV cache": (KV8_ROUTED, 0, "3 pass"),
    "a test that failed on what fails here": (MIXED_FAIL + FAILED, 1, "phases or routings failed"),
    "a test that failed on a prompt not emulated": (
        "    m gpu (Int8) prompt 0 (12 tokens), shadow: NOT_EMULATED (why)\n" + PURE + FAILED,
        1,
        "1 prompts not emulated",
    ),
    "a failed test, its output printed twice": (
        (MIXED_FAIL + FAILED) * 2,
        1,
        "phases or routings failed",
    ),
    "a failed test beside a passed one": (MIXED_FAIL + OK + PURE + FAILED, 2, "failed, with"),
    "a test without a result, rerun later in the file": (
        RUNNING + PURE + WATCHDOG + RUNNING + PURE + OK,
        2,
        "without a result",
    ),
    "no verdict in a failed test, a later one passing": (
        UNSCORED + MIXED_FAIL + FAILED + OK,
        2,
        "lines or blocks unparsed",
    ),
    "a nextest run with its summary": (STARTING + RUNNING + PURE + OK + SUMMARY, 0, "3 pass"),
    "a machine that died during the second test": (
        STARTING + RUNNING + PURE + OK + "        SLOW [> 60.000s] (---) infr-llama::gate b\n",
        2,
        "without a result",
    ),
    "a nextest run cut before the next one": (
        STARTING + RUNNING + PURE + OK + STARTING + RUNNING + PURE + OK + SUMMARY,
        2,
        "without a result",
    ),
    "an emulation error after the table scores": (
        PURE + UNSCORED + FAILED + PANIC,
        2,
        "lines or blocks unparsed",
    ),
    "a watchdog during emulation": (PURE + RUNNING + UNSCORED + WATCHDOG, 2, "without a result"),
    "a watchdog after the last verdict": (RUNNING + PURE + WATCHDOG, 2, "without a result"),
    "a device lost before the next prompt logs": (
        RUNNING + PURE + FAILED + PANIC,
        2,
        "failed, with nothing that fails here: x",
    ),
    "an empty log": ("", 2, "no phase scored"),
    "a test aborted": (PURE + "    (test aborted with signal 15: SIGTERM)\n", 2, "aborted:"),
    "a test stopped": (PURE + "     SIGINT [ 1.0s] ( 3/29) infr-llama::gate x\n", 2, "aborted: x"),
    "tests not run": (PURE + "warning: 2/9 tests were not run due to interrupt\n", 2, "not run:"),
}
# Damaged logs: each is put after a block that scores, which must not turn it into a pass.
DAMAGED = {
    "a run whose test run never ended": UNSCORED,
    "a run without a verdict in a failed test": UNSCORED + FAILED,
    "a block cut after its header": PURE[: PURE.index("      first")],
    "a block cut after first": PURE[: PURE.index("      prefill  [")],
    "a block without prefill": cut(PURE, "prefill  ["),
    "a block without decode": cut(PURE, "decode   ["),
    "a FAIL verdict without its reason": edit(PURE, "shadow: PASS", "shadow: FAIL"),
    "a PASS verdict with a FAIL line": edit(
        failed(PURE, "decode [F32]: kl_mean 1"), "FAIL", "PASS"
    ),
    "a FAIL line outside a block": PURE + "      FAIL: decode [F32]: kl_max 9\n",
    "a cut phase line": edit(PURE, " mixed=false", ""),
    "a phase line with a prefix": PURE + "junk decode   [F32] kl_max=1.0\n",
    "a phase line cut inside a value": PURE + "      decode   [F32] kl_ma\n",
    "a garbled routing line beside whole phases": PURE.rstrip("\n") + "\n      routing  flips=\n",
    "a shadow header of its own that does not parse": PURE + "    x, shadow: MAYBE\n",
    "no header": edit(PURE, "shadow: PASS", "shadows: PASS"),
    "an unknown verdict": edit(PURE, "shadow: PASS", "shadow: MAYBE"),
    # Renamed, so no precision block of an earlier run answers for it.
    "no precision block": edit(PURE[PURE.index("    synthetic-f32", 10) :], "f32 ", "x "),
    "an unknown data type": edit(MIXED_FAIL, "linear Int8/b32;", "linear Int4;"),
    "a mixed flag against the precision block": edit(MIXED, "mixed=true", "mixed=false"),
    "an unknown FAIL line": edit(MIXED_FAIL, "FAIL: prefill", "FAIL: perhaps"),
    "a stale kl_max floor": edit(PURE, "bound=5.0000e-5", "bound=6.0000e-5"),
    "a stale kl_mean floor": edit(PURE, "bound=1.0000e-5", "bound=2.0000e-5"),
    "a stale near tie": edit(PURE, "near=0.25", "near=0.50"),
}
# The class a mixed phase is held to: (Linear types, prefill KV, decode KV, phase, class).
CLASSES = (
    ("F32 F16-operand", "F16", "F16", "prefill", "F32"),
    ("F16-operand BF16-operand", "F16", "F16", "prefill", "F16-operand"),
    ("BF16-operand Int8/b32", "F16", "F16", "prefill", "BF16-operand"),
    ("F16-operand Int8/b32", "Q8_0", "Q8_0", "prefill", "KV8"),
    ("Int8/b32 FP8", "Q8_0", "Q8_0", "prefill", "Int8"),
    ("F32 Int8/b32", "Q8_0", "F16", "decode", "KV8"),
    ("F32 Int8/b32", "F16", "F16", "decode", "F32"),
)


class ScoreGateLog(unittest.TestCase):
    def test_the_floors_are_the_ones_the_harness_holds(self):
        script = runpy.run_path(str(SCRIPT))
        source = BOUNDS.read_text(encoding="utf-8")
        multiple = re.search(r"SHADOW_KL_MULTIPLE: f64 = ([\d.]+);", source)[1]
        self.assertEqual(script["KL_MULTIPLE"], float(multiple))
        rows = re.findall(r"\bf\((\w+), (\w+), ([^,]+), ([^,]+), ([^,]+), ([^,)]+)\)", source)
        held = {}
        for variant, phase, *numbers in rows:
            held[VARIANTS[variant], phase.lower()] = tuple(map(float, numbers))
        ours = {
            (cls, phase): (*floors[i], script["ROUTE_SHARE"][cls])
            for cls, floors in script["FLOORS"].items()
            for i, phase in enumerate(script["PHASES"])
        }
        self.assertEqual(ours, held)

    def test_a_mixed_phase_takes_the_finest_class_of_its_types_and_kv(self):
        script = runpy.run_path(str(SCRIPT))
        for types, prefill_kv, decode_kv, phase, cls in CLASSES:
            with self.subTest(types=types, kv=(prefill_kv, decode_kv), phase=phase):
                line = "Int8 MIXED; linear {}; attention F32; KV {}"
                math_of_run = {
                    "prefill": script["math_line"](line.format(types, prefill_kv)),
                    "decode": script["math_line"](line.format(types, decode_kv)),
                }
                row = dict(phase=phase, cls="Int8", mixed=True, floor=None, near=1.5)
                row.update(dict.fromkeys(("off_max", "off_mean", "kl_max", "kl_mean"), 0.0))
                row.update(dict.fromkeys(("bound_max", "bound_mean", "widest"), 0.0))
                block_of_run = {"math": math_of_run, "fails": []}
                self.assertEqual(script["score"](block_of_run, row)[1], cls)

    def test_the_excerpt_fails_only_the_mixed_phases_over_the_finest_floor(self):
        done = run(LOG)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertEqual(done.stderr, "")
        lines = re.findall(r"^(.+? prompt \d+ \w+): .*; FAIL: ([^\[\n]*)", done.stdout, re.M)
        self.assertEqual(
            lines,
            [
                ("bonsai2-2b gpu prompt 0 first", "kl_mean"),
                ("bonsai2-2b gpu prompt 0 prefill", "kl_mean "),
            ],
        )
        self.assertIn("16 phases scored: 14 pass, 2 fail, 0 undecided", done.stdout)
        self.assertIn("models: bonsai2-2b, gemma3-1b, synthetic-f32, synthetic-moe", done.stdout)

    def test_each_log_gets_its_exit_status(self):
        for name, (log, status, said) in CASES.items():
            with self.subTest(name):
                done = run(log)
                self.assertEqual(done.returncode, status, done.stdout + done.stderr)
                self.assertIn(said, done.stdout)

    def test_a_canvas_phase_is_scored_and_checked(self):
        denoise_math = "denoise: F32; linear F32; attention F32; KV F16"
        denoise_row = (
            "      denoise  [F32] kl_max=1.0000e-6 (pos 0, offset=0.0000e0, bound=5.0000e-5, "
            "floor=n/a) kl_mean=5.0000e-7 (offset=0.0000e0, bound=1.0000e-5) top1=16/16 "
            "(near=0.25, widest=0.000) mixed=false"
        )
        # Pure denoise phase passes.
        with_math, n = re.subn(r"(?m)^(\s*)decode: .*$", rf"\g<0>\n\g<1>{denoise_math}", PURE)
        self.assertEqual(n, 1)
        whole = with_math.rstrip("\n") + "\n" + denoise_row + "\n\n"
        done = run(whole)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("4 phases scored: 4 pass", done.stdout)

        # Mixed denoise phase over its finest type's floor fails.
        mixed = edit(
            edit(
                edit(
                    whole,
                    denoise_math,
                    "denoise: Int8 MIXED; linear F32 Int8/b32; attention F32; KV F16",
                ),
                "denoise  [F32] kl_max=1.0000e-6 (pos 0, offset=0.0000e0, bound=5.0000e-5",
                "denoise  [Int8] kl_max=1.0000e-4 (pos 0, offset=0.0000e0, bound=1.0000e-2",
            ),
            "top1=16/16 (near=0.25, widest=0.000) mixed=false",
            "top1=16/16 (near=1.50, widest=0.000) mixed=true",
        )
        done = run(mixed)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("FAIL: kl_max", done.stdout)

        # Precision block with denoise but missing denoise phase line is damaged (exit 2).
        done = run(with_math)
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)

        # `denoise: no tagged op` expects no denoise phase line.
        empty, n = re.subn(
            r"(?m)^(\s*)decode: .*$", r"\g<0>\n\g<1>denoise: no tagged op", PURE
        )
        self.assertEqual(n, 1)
        done = run(empty)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("3 phases scored: 3 pass", done.stdout)

    def test_a_damaged_log_is_never_a_pass(self):
        for name, log in DAMAGED.items():
            with self.subTest(name):
                done = run(MIXED + log)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
