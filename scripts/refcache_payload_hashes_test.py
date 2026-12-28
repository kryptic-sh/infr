"""Tests of refcache-payload-hashes.py on entries built here byte by byte: `python3 -B -m unittest
scripts/refcache_payload_hashes_test.py`. CI runs no Python, so run it when the script or the
reference cache's format changes.
"""

import hashlib
import os
import pathlib
import re
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).parent
SCRIPT = HERE / "refcache-payload-hashes.py"
ORACLE = HERE.parent / "crates/infr-llama/src/tolerance/oracle.rs"
ENVELOPE = HERE.parent / "crates/infr-core/src/kernel_cache/envelope.rs"

SHARD = "b1e34f38" + "0" * 56
# The lines of `Oracle::key` in their order, the configuration cut to one path and its
# `config-debug` line to one field.
KEY = (
    "infr tolerance reference\n"
    "machine x86_64 linux\n"
    f"shard 0 429183456 {SHARD}\n"
    "backend cpu-reference\n"
    f"prompt 12 {'d' * 64}\n"
    "steps 4\n"
    "head All\n"
    "pick greedy\n"
    "route none\n"
    "config\n"
    'kv.ring="true"\n'
    "config-debug EngineConfig { kv: KvCfg { ring: true } }\n"
)
EMULATED = KEY.replace(
    "backend cpu-reference\n",
    f"backend cpu-reference-emulated\nemulation {'e' * 64}\nshape GraphShape\n",
)

# `seal(*b"INFRTRE4", key, b"foobar")`, written out by hand. The checksum is `fnv1a` of
# "foobar", 0xf8ac2471f73967e8: its multiplier is not the published FNV-1a 64 prime, so neither is
# the value.
KNOWN_KEY = (
    b"infr tolerance reference\n"
    b"machine x86_64 windows\n"
    b"shard 0 6 abababababab\n"
    b"backend cpu-reference\n"
    b"prompt 3 cdcd\n"
    b"steps 1\n"
    b"head Off\n"
    b"pick along 1 0123456789\n"
)
KNOWN = (
    b"INFRTRE4"
    b"\x01\x00"  # version
    b"\x94\x00"  # key length, 148
    b"\x06\x00\x00\x00\x00\x00\x00\x00"  # payload length
    b"\xe8\x67\x39\xf7\x71\x24\xac\xf8"  # payload hash
    + KNOWN_KEY
    + b"foobar"
)
FOOBAR_SHA256 = "c3ab8ff13720e8ad9047dd39466b3c8974e592c2fa383d4a3960714caef0c4f2"


def sealed(key, payload, magic=b"INFRTRE4"):
    """The envelope `seal` writes around `payload` under `key`."""
    checksum = 0xCBF29CE484222325
    for byte in payload:
        checksum = (checksum ^ byte) * 0x1000000001B3 % 2**64
    header = magic + struct.pack("<HHQQ", 1, len(key), len(payload), checksum)
    return header + key + payload


def store(generation, data, key):
    """`data` as the entry of `key` in `generation`, named as the cache names it."""
    generation.mkdir(parents=True, exist_ok=True)
    path = generation / f"e-{hashlib.sha256(key).hexdigest()}.ref"
    path.write_bytes(data)
    return path


def script(*args, env=None):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env=env,
    )


def rows(text):
    """A list's rows, its header left out."""
    return [row for row in text.splitlines() if not row.startswith("#")]


class RefcachePayloadHashes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)

    def machine(self, name, entries, generation="a"):
        """A cache root holding `entries`, `(key text, payload)` pairs; its path."""
        root = self.tmp / name
        for key, payload in entries:
            key = key.encode()
            store(root / f"g-{generation * 32}", sealed(key, payload), key)
        return root

    def listing(self, name, entries, cpu=None):
        """The saved list of a machine holding `entries`, its CPU model made its own name so
        that two lists are of two machines, or `cpu`."""
        path = self.tmp / f"{name}.list"
        # A root of its own, whatever this name held before.
        root = pathlib.Path(tempfile.mkdtemp(dir=self.tmp)) / name
        run = script("list", "--name", name, "--out", path, self.machine(root, entries))
        self.assertEqual((run.returncode, run.stdout), (0, ""), run.stderr)
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"(?m)^# cpu .*$", f"# cpu {cpu or name}", text)
        path.write_text(text, encoding="utf-8")
        return path

    def compare(self, a, b, code, *flags):
        lists = self.listing("a", a), self.listing("b", b)
        run = script("compare", *flags, *lists)
        self.assertEqual(run.returncode, code, run.stdout + run.stderr)
        return run.stdout

    def refused(self, run, reason):
        self.assertEqual((run.returncode, run.stdout), (2, ""), reason + run.stderr)
        self.assertIn(reason, run.stderr)

    def windows(self, key):
        self.assertIn("x86_64 linux", key)
        return key.replace("x86_64 linux", "x86_64 windows")

    def test_an_entry_as_seal_writes_it_is_listed(self):
        path = store(self.tmp / f"g-{'a' * 32}", KNOWN, KNOWN_KEY)
        run = script("list", "--name", "intel-linux", path.parent)
        self.assertEqual(run.returncode, 0, run.stderr)
        header = run.stdout.splitlines()[:7]
        self.assertEqual(
            header[:5],
            [
                "# list-format 1",
                "# magic INFRTRE4",
                "# name intel-linux",
                f"# generation g-{'a' * 32}",
                "# machine x86_64 windows",
            ],
        )
        self.assertRegex(header[5], r"^# cpu .+")
        self.assertRegex(header[6], r"^# date \d{4}-\d\d-\d\d$")
        anywhere = KNOWN_KEY.replace(b"machine x86_64 windows", b"machine * *")
        self.assertEqual(
            rows(run.stdout),
            [
                f"{hashlib.sha256(anywhere).hexdigest()}\t{FOOBAR_SHA256}\t6\t"
                "plain, prompt 3, steps 1, head Off, pick along 01234567, shard abababab"
            ],
        )
        self.assertIn("1 entries", run.stderr)
        self.assertEqual(script("key", path).stdout, KNOWN_KEY.decode())

    def test_a_listing_is_sorted_and_labels_an_emulated_entry(self):
        path = self.listing("a", [(KEY, b"one"), (EMULATED, b"two")])
        listed = rows(path.read_text(encoding="utf-8"))
        self.assertEqual(listed, sorted(listed))
        self.assertEqual(
            sorted(row.split("\t")[3].split(", ")[0] for row in listed),
            ["emulated eeeeeeee", "plain"],
        )

    def test_two_machines_entries_match_though_their_names_differ(self):
        linux = [(KEY, b"one"), (EMULATED, b"two")]
        windows = [(self.windows(key), payload) for key, payload in linux]
        out = self.compare(linux, windows, 0)
        self.assertIn("2 equal, 0 different, 0 missing", out)
        names = [{p.name for p in self.tmp.glob(f"*/{m}/*/e-*.ref")} for m in "ab"]
        self.assertEqual([len(n) for n in names], [2, 2])
        self.assertFalse(names[0] & names[1])

    def test_a_flipped_payload_bit_is_found(self):
        out = self.compare([(KEY, b"one")], [(self.windows(KEY), b"onf")], 1)
        self.assertIn("differs: ", out)
        self.assertIn("plain, prompt 12", out)
        self.assertIn("0 equal, 1 different", out)

    def test_a_difference_outranks_a_missing_entry(self):
        self.compare([(KEY, b"one"), (EMULATED, b"two")], [(KEY, b"onf")], 1)

    def test_a_config_difference_is_missing_not_matched(self):
        other = KEY.replace('kv.ring="true"', 'kv.ring="false"')
        both = (EMULATED, b"two")
        out = self.compare([(KEY, b"one"), both], [(other, b"one"), both], 2)
        self.assertIn("1 equal, 0 different, 2 missing", out)

    def test_nothing_matched_is_no_pass(self):
        other = KEY.replace("steps 4", "steps 5")
        out = self.compare([(KEY, b"one")], [(other, b"one")], 2)
        self.assertIn("0 in every list", out)

    def test_greedy_asks_only_the_references_own_runs_to_be_everywhere(self):
        along = KEY.replace("pick greedy", f"pick along 4 {'1' * 64}")
        other_tokens = along.replace("1" * 64, "2" * 64)
        a = [(KEY, b"one"), (along, b"two"), (EMULATED, b"three")]
        b = [(self.windows(KEY), b"one"), (self.windows(other_tokens), b"two")]
        self.compare(a, b, 2)
        out = self.compare(a, b, 0, "--greedy")
        self.assertIn("1 equal, 0 different, 0 missing", out)
        self.assertIn("1 greedy equal in every list, 3 other entries not in every list", out)
        self.compare([(KEY, b"one")], [(KEY, b"onf")], 1, "--greedy")

    def test_greedy_reports_any_key_whose_payloads_differ(self):
        along = KEY.replace("pick greedy", f"pick along 4 {'1' * 64}")
        a = [(KEY, b"one"), (along, b"two")]
        out = self.compare(a, [(KEY, b"one"), (along, b"twp")], 1, "--greedy")
        self.assertIn("differs: ", out)
        self.assertIn("pick along 11111111", out)
        # Held by two of three lists: its absence says nothing, its difference does.
        lists = [
            self.listing("a", a),
            self.listing("b", [(KEY, b"one"), (along, b"twp")]),
            self.listing("c", [(KEY, b"one")]),
        ]
        run = script("compare", "--greedy", *lists)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn("differs: ", run.stdout)
        self.assertNotIn("missing from c", run.stdout)
        # And a difference is one even where no greedy entry is there to ask about.
        self.compare([(along, b"two")], [(along, b"twp")], 1, "--greedy")

    def test_greedy_with_no_greedy_entry_is_no_pass(self):
        lists = [self.listing(name, [(EMULATED, b"one")]) for name in "ab"]
        run = script("compare", "--greedy", *lists)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertIn("0 greedy equal", run.stdout)

    def test_greedy_entries_must_be_in_every_list(self):
        other = KEY.replace("prompt 12", "prompt 13")
        self.compare([(KEY, b"one"), (other, b"two")], [(KEY, b"one")], 2, "--greedy")

    def test_three_lists_are_compared_and_one_is_refused(self):
        a = self.listing("a", [(KEY, b"one")])
        b = self.listing("b", [(KEY, b"one")])
        c = self.listing("c", [(KEY, b"onf")])
        run = script("compare", a, b, c)
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertIn("    c: payload", run.stdout)
        d = self.listing("d", [(EMULATED, b"one")])
        run = script("compare", a, b, d)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertIn("missing from d: ", run.stdout)
        self.refused(script("compare", a), "two or more lists")

    def test_one_machine_compared_with_itself_is_warned_of(self):
        a = self.listing("a", [(KEY, b"one")], cpu="one CPU")
        b = self.listing("b", [(KEY, b"one")], cpu="one CPU")
        run = script("compare", a, b)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("a: x86_64 linux, cpu one CPU, generation g-", run.stdout)
        self.assertIn("WARNING: a and b have the same machine", run.stdout.splitlines()[-1])
        self.assertIn("warning: a and b", run.stderr)
        for other in (
            self.listing("c", [(KEY, b"one")], cpu="another CPU"),
            self.listing("d", [(self.windows(KEY), b"one")], cpu="one CPU"),
        ):
            run = script("compare", a, other)
            self.assertNotIn("WARNING", run.stdout)
            self.assertNotIn("warning", run.stderr)

    def test_a_list_that_cannot_be_trusted_is_no_pass(self):
        good = self.listing("a", [(KEY, b"one")])
        text = self.listing("b", [(KEY, b"one")]).read_text(encoding="utf-8")
        header = "".join(text.splitlines(keepends=True)[:7])
        row = rows(text)[0]
        other_payload = row.replace(row.split("\t")[1], "0" * 64)
        cases = {
            "": "an empty list",
            header: "an empty list",
            "junk\n": "no `list-format` line",
            row + "\n": "no `list-format` line",
            "".join(header.splitlines(keepends=True)[:3]): "cut short",
            text.replace("list-format 1", "list-format 2"): "list-format 2",
            text.replace("INFRTRE4", "INFRTRE3"): "magic INFRTRE3",
            text.replace("name b", "name a"): "a second list named a",
            text + row + "\n": "listed twice",
            text + other_payload + "\n": "listed twice",
            text.replace("\t3\t", "\tthree\t"): "not a line",
            header + "junk\n": "not a line",
        }
        bad = self.tmp / "bad.list"
        for content, reason in cases.items():
            bad.write_text(content, encoding="utf-8")
            self.refused(script("compare", good, bad), reason)
        self.refused(script("compare", good, self.tmp / "absent.list"), "absent.list")

    def test_a_list_with_a_byte_order_mark_is_read(self):
        a = self.listing("a", [(KEY, b"one")])
        b = self.listing("b", [(KEY, b"one")])
        text = b.read_text(encoding="utf-8")
        for encoding in ("utf-8-sig", "utf-16"):
            b.write_text(text, encoding=encoding)
            run = script("compare", a, b)
            self.assertEqual(run.returncode, 0, encoding + run.stderr)

    def test_stdout_is_utf_8_whatever_the_console_takes(self):
        lists = [self.listing(n, [(KEY, b"one")], cpu=f"{n} \u2603") for n in "ab"]
        # Without -I, which would ignore the variable that stands in for a narrow console.
        run = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "compare", *map(str, lists)],
            capture_output=True,
            check=False,
            env=dict(os.environ, PYTHONIOENCODING="ascii"),
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("a \u2603".encode(), run.stdout)

    def test_stdout_has_lf_line_ends(self):
        root = self.machine("a", [(KEY, b"one")])
        command = [sys.executable, "-I", "-B", str(SCRIPT), "list", "--name", "a", str(root)]
        out = subprocess.run(command, capture_output=True, check=True).stdout
        self.assertNotIn(b"\r", out)
        self.assertEqual(out.count(b"\n"), 8)

    def test_a_damaged_entry_is_refused_by_name(self):
        data = sealed(KEY.encode(), b"payload")
        flipped = bytearray(data)
        flipped[data.index(b"steps 4")] ^= 1
        cases = {
            "checksum": data[:-1] + bytes([data[-1] ^ 1]),
            "its header says": data[:-1],
            "shorter than the header": data[:20],
            "magic": sealed(KEY.encode(), b"payload", b"INFRTRE9"),
            "version": data[:8] + b"\x02\x00" + data[10:],
            "the name is not the hash of the key": bytes(flipped),
        }
        for number, (reason, damaged) in enumerate(cases.items()):
            generation = self.tmp / str(number) / f"g-{'a' * 32}"
            store(generation, sealed(EMULATED.encode(), b"whole"), EMULATED.encode())
            path = store(generation, damaged, KEY.encode())
            for run in (script("list", "--name", "a", generation), script("key", path)):
                self.refused(run, reason)
                self.assertIn(path.name, run.stderr, reason)

    def test_an_entry_under_another_entrys_name_is_refused(self):
        generation = self.tmp / f"g-{'a' * 32}"
        path = store(generation, sealed(KEY.encode(), b"one"), EMULATED.encode())
        for run in (script("list", "--name", "a", generation), script("key", path)):
            self.refused(run, "the name is not the hash of the key")
        copy = self.tmp / "copy"
        copy.write_bytes(path.read_bytes())
        self.assertEqual(script("key", copy).stdout, KEY)

    def test_a_key_that_is_not_understood_is_refused(self):
        machine = "machine x86_64 linux\n"
        cases = {
            "0 `machine` lines": KEY.replace(machine, ""),
            "2 `machine` lines": KEY.replace(machine, machine * 2),
            # The line is replaced only in the shape the cache writes it.
            "has 0 `machine` lines": KEY.replace(machine, "machine x86_64 linux gnu\n"),
            "unknown backend": KEY.replace("backend cpu-reference", "backend other"),
            "no `pick` line": KEY.replace("pick greedy\n", ""),
        }
        for number, (reason, key) in enumerate(cases.items()):
            root = self.machine(str(number), [(key, b"one")])
            self.refused(script("list", "--name", "a", root), reason)

    def test_entries_of_two_machines_are_not_one_list(self):
        root = self.machine("a", [(KEY, b"one"), (self.windows(EMULATED), b"two")])
        self.refused(script("list", "--name", "a", root), "several machines")

    def test_a_list_takes_a_plain_name(self):
        root = self.machine("a", [(KEY, b"one")])
        self.assertEqual(script("list", root).returncode, 2)
        self.refused(script("list", "--name", "two words", root), "--name")
        self.refused(script("list", "--name", "a", "--jobs", "0", root), "--jobs")

    def test_a_failed_run_leaves_an_older_list_and_says_so(self):
        out = self.tmp / "old.list"
        out.write_text("older\n", encoding="utf-8")
        root = self.tmp / "absent"
        run = script("list", "--name", "a", "--out", out, root)
        self.refused(run, "old.list: left as it was")
        self.assertEqual(out.read_text(encoding="utf-8"), "older\n")
        # The directory of `--out` is looked at first, before the root is.
        run = script("list", "--name", "a", "--out", self.tmp / "no/new.list", root)
        self.refused(run, "its directory does not exist")

    def test_one_process_and_several_list_alike(self):
        entries = [(KEY.replace("prompt 12", f"prompt {n}"), b"x") for n in range(12)]
        root = self.machine("a", entries)
        runs = [script("list", "--name", "a", "--jobs", jobs, root) for jobs in (1, 3)]
        for run in runs:
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("hashed 10 of 12", run.stderr)
            self.assertIn("hashed 12 of 12", run.stderr)
        self.assertEqual(len(rows(runs[0].stdout)), 12)
        self.assertEqual(runs[0].stdout, runs[1].stdout)

    def test_the_default_root_is_the_caches(self):
        home = self.tmp / "home"
        xdg = self.tmp / "xdg"
        for base, prompt in ((home / ".cache", "prompt 1"), (xdg, "prompt 2")):
            key = KEY.replace("prompt 12", prompt).encode()
            generation = base / "infr/tolerance-reference" / f"g-{'a' * 32}"
            store(generation, sealed(key, b"one"), key)
        env = dict(os.environ, HOME=str(home), USERPROFILE=str(home))
        for value, label in ((str(xdg), "prompt 2"), ("xdg", "prompt 1"), (None, "prompt 1")):
            env.pop("XDG_CACHE_HOME", None)
            if value is not None:
                env["XDG_CACHE_HOME"] = value
            run = script("list", "--name", "a", env=env)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn(f"plain, {label}, ", run.stdout, value)

    def test_an_unexpected_error_is_no_difference(self):
        code = (
            "import runpy, sys\n"
            f"m = runpy.run_path({str(SCRIPT)!r})\n"
            "def broken(args): raise RuntimeError('boom')\n"
            "m['main'].__globals__['compare'] = broken\n"
            "sys.argv = ['x', 'compare', 'a', 'b']\n"
            "sys.exit(m['main']())\n"
        )
        run = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertIn("unexpected RuntimeError: boom", run.stderr)

    def test_the_format_is_the_one_the_rust_sources_write(self):
        constants = runpy.run_path(str(SCRIPT))
        oracle = ORACLE.read_text(encoding="utf-8")
        envelope = ENVELOPE.read_text(encoding="utf-8")

        def held(source, pattern):
            found = re.search(pattern, source)
            self.assertIsNotNone(found, pattern)
            return found[1]

        magic = held(oracle, r'const ENTRY_MAGIC: \[u8; 8\] = \*b"(\w+)";')
        self.assertEqual(constants["ENTRY_MAGIC"], magic.encode())
        for name in ("ROOT_NAME", "STAMP_NAME"):
            self.assertEqual(constants[name], held(oracle, rf'const {name}: &str = "([^"]+)";'))
        held(oracle, r'("machine \{\} \{\}",\s+std::env::consts::ARCH,\s+std::env::consts::OS)')
        version = held(envelope, r"const FORMAT_VERSION: u16 = (\d+);")
        self.assertEqual(constants["FORMAT_VERSION"], int(version))
        offset = held(envelope, r"let mut h: u64 = (0x[0-9a-f_]+);")
        self.assertEqual(constants["FNV_OFFSET"], int(offset, 16))
        prime = held(envelope, r"h\.wrapping_mul\((0x[0-9a-f_]+)\)")
        self.assertEqual(constants["FNV_PRIME"], int(prime, 16))

    def test_several_generations_are_read_only_when_asked(self):
        root = self.machine("a", [(KEY, b"one")])
        self.machine("a", [(EMULATED, b"two")], generation="b")
        run = script("list", "--name", "a", root)
        self.assertEqual((run.returncode, run.stdout), (2, ""))
        for name in ("g-" + "a" * 32, "g-" + "b" * 32):
            self.assertIn(f"{name}  1 entries, last used never", run.stderr)
        one = script("list", "--name", "a", "--gen", "g-" + "b" * 32, root)
        self.assertEqual((one.returncode, len(rows(one.stdout))), (0, 1), one.stderr)
        self.assertIn("emulated", one.stdout)

    def test_a_cache_without_entries_is_no_pass(self):
        (self.tmp / "root" / f"g-{'a' * 32}").mkdir(parents=True)
        self.refused(script("list", "--name", "a", self.tmp / "root"), "no entry")
        self.refused(script("list", "--name", "a", self.tmp / "absent"), "not a directory")


if __name__ == "__main__":
    unittest.main()
