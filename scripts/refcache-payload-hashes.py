#!/usr/bin/env python3
"""Compare the CPU references two machines stored in the tolerance gate's reference cache
(docs/testing/gpu-tolerance/reference-cache.md, "The reference cache").

    python3 scripts/refcache-payload-hashes.py list --name NAME [--out FILE]
        [--gen GENERATION] [--jobs N] [DIR]
    python3 scripts/refcache-payload-hashes.py compare [--greedy] LIST LIST [LIST...]
    python3 scripts/refcache-payload-hashes.py key FILE

`list` reads a cache root (default: infr's own) or one generation directory. After a `#` header
saying where the list is from, it prints a line per entry, tab-separated and sorted: the SHA-256
of the entry's key without the machine it names, the SHA-256 of the payload, the payload's
length, and a label. An entry file's name hashes the whole key, machine included, so names do not
match across machines. `--name` is what `compare` calls the machine, such as `intel-linux`; give
no host name. Run `list` on the machine that computed the entries: the header's CPU model is the
one `list` runs on.

A generation is one build's code, and an entry's key does not hold it: make the lists you compare
at one commit. A root with several generations is refused unless `--gen` says which to read.

`compare` matches lists by the key hash. That two machines compute the same bits is shown by
`--greedy`: every plain entry of the reference's own greedy runs is in every list and equal,
since no card has a part in them. Other entries are forced along tokens (the GPU's, which can
differ by card, or the reference's own, which a key does not tell apart from those), run only in
the configurations a card runs, or emulate a card's kernels. One key is one question, so a
payload that differs between two lists is a difference whatever the entry; only the absence of
one of these others says nothing, and `--greedy` ignores it.

`key` prints an entry's key, to find out why two machines' keys do not match.

Hashing is slow in pure Python: expect around 8 MB of payload a second in each of `--jobs`
processes, each holding one entry in memory.

Exit status:
0  done; for `compare`, no payload differs and every entry it asks for (with `--greedy`, every
   greedy one, at least one) is in every list. With the warning that two lists are of one
   machine and CPU model, that is no proof across machines.
1  `compare`: a payload differs between two lists (whether or not an entry is also missing)
2  no answer (never read as a pass): a file or list that cannot be read, no entry to list, an
   empty list, nothing in every list, an entry missing from a list, a refused listing or
   comparison, or an unexpected error
"""

import argparse
import concurrent.futures
import hashlib
import itertools
import os
import pathlib
import re
import struct
import sys
import time

# The cache's format, from crates/infr-llama/src/tolerance/oracle.rs (names, magic, key) and
# crates/infr-core/src/kernel_cache/envelope.rs (`seal`, `unseal`, `fnv1a`).
ENTRY_MAGIC = b"INFRTRE4"  # ENTRY_MAGIC
FORMAT_VERSION = 1  # FORMAT_VERSION
# magic, format version, key length, payload length, payload hash
HEADER = struct.Struct("<8sHHQQ")
FNV_OFFSET = 0xCBF29CE484222325
# `fnv1a`'s own multiplier, which is not the published FNV-1a 64 prime.
FNV_PRIME = 0x1000000001B3
ROOT_NAME = "tolerance-reference"  # ROOT_NAME, under infr's cache directory
STAMP_NAME = "last-used.stamp"  # STAMP_NAME, rewritten at every open
GENERATION = re.compile(r"g-[0-9a-f]{32}")
ENTRY_NAME = re.compile(r"e-[0-9a-f]{64}\.ref")
# The one part of a key that names the machine, and what it is hashed as.
MACHINE_LINE = re.compile(rb"^machine [^ \n]+ [^ \n]+$", re.MULTILINE)
ANY_MACHINE = b"machine * *"
# The layout of a list: its `#` header lines, in this order, then a row per entry.
LIST_FORMAT = 1
HEADER_FIELDS = ("list-format", "magic", "name", "generation", "machine", "cpu", "date")
MACHINE_NAME = re.compile(r"[A-Za-z0-9._-]+")
MAX_DEFAULT_JOBS = 4
PROGRESS_EVERY = 10


class Failure(Exception):
    """A reason to give no answer."""


def default_root():
    """`RefCache::default_root`: `infr_plat::paths::cache_dir` joined with the cache's name."""
    base = pathlib.Path(os.environ.get("XDG_CACHE_HOME", ""))
    if not base.is_absolute():
        base = pathlib.Path.home() / ".cache"
    return base / "infr" / ROOT_NAME


def fnv1a(data):
    h = FNV_OFFSET
    for byte in data:
        h = ((h ^ byte) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def read_entry(path):
    """The key and payload of the entry at `path`, checked as `unseal` checks them."""
    try:
        data = pathlib.Path(path).read_bytes()
    except OSError as e:
        raise Failure(f"{path}: {e.strerror}") from e
    if len(data) < HEADER.size:
        raise Failure(f"{path}: {len(data)} bytes, shorter than the header")
    magic, version, key_len, payload_len, checksum = HEADER.unpack_from(data)
    if magic != ENTRY_MAGIC:
        raise Failure(f"{path}: magic {magic!r}, this script reads {ENTRY_MAGIC!r}")
    if version != FORMAT_VERSION:
        raise Failure(f"{path}: envelope version {version}, this script reads {FORMAT_VERSION}")
    want = HEADER.size + key_len + payload_len
    if len(data) != want:
        raise Failure(f"{path}: {len(data)} bytes, its header says {want}")
    start = HEADER.size + key_len
    payload = memoryview(data)[start:]
    if fnv1a(payload) != checksum:
        raise Failure(f"{path}: the payload fails its checksum")
    key = data[HEADER.size : start]
    name = pathlib.Path(path).name
    # A file under another name, such as a copy made to look at, has no name to hold it to.
    if ENTRY_NAME.fullmatch(name) and name != f"e-{hashlib.sha256(key).hexdigest()}.ref":
        raise Failure(f"{path}: the name is not the hash of the key")
    return key, payload


def field(path, key, name):
    """The rest of the key's first `name` line."""
    found = re.search(rf"^{name} (.*)$", key, re.MULTILINE)
    if not found:
        raise Failure(f"{path}: its key has no `{name}` line")
    return found[1]


def label(path, key):
    text = key.decode("utf-8", errors="replace")
    backend = field(path, text, "backend")
    if backend == "cpu-reference":
        kind = "plain"
    elif backend == "cpu-reference-emulated":
        kind = f"emulated {field(path, text, 'emulation')[:8]}"
    else:
        raise Failure(f"{path}: unknown backend `{backend}`")
    pick = field(path, text, "pick").split()
    if pick[0] == "along":
        pick = ["along", pick[-1][:8]]
    return ", ".join(
        [
            kind,
            f"prompt {field(path, text, 'prompt').split()[0]}",
            f"steps {field(path, text, 'steps')}",
            f"head {field(path, text, 'head')}",
            f"pick {' '.join(pick)}",
            f"shard {field(path, text, 'shard 0').split()[-1][:8]}",
        ]
    )


def hash_entry(path):
    """The machine the entry at `path` names, its row of a list, and no error; or the reason
    it has none. A worker process runs this, so it returns the failure."""
    try:
        key, payload = read_entry(path)
        machines = MACHINE_LINE.findall(key)
        if len(machines) != 1:
            raise Failure(f"{path}: its key has {len(machines)} `machine` lines, expected one")
        row = "\t".join(
            [
                hashlib.sha256(MACHINE_LINE.sub(ANY_MACHINE, key)).hexdigest(),
                hashlib.sha256(payload).hexdigest(),
                str(len(payload)),
                label(path, key),
            ]
        )
    except Failure as e:
        return None, None, str(e)
    return machines[0].decode("utf-8", errors="replace").removeprefix("machine "), row, None


def hash_entries(files, jobs):
    """`hash_entry` of each of `files`, in `jobs` processes, the progress on stderr."""
    pool = concurrent.futures.ProcessPoolExecutor(jobs) if jobs > 1 else None
    try:
        results = (pool.map if pool else map)(hash_entry, files)
        for done, result in enumerate(results, 1):
            if done % PROGRESS_EVERY == 0 or done == len(files):
                print(f"hashed {done} of {len(files)}", file=sys.stderr)
            yield result
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def cpu_model():
    """The CPU's name where the OS tells it simply."""
    try:
        if sys.platform == "win32":
            import winreg

            where = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, where) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        for row in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if row.startswith("model name"):
                return row.partition(":")[2].strip()
    except OSError:
        pass
    return "unknown"


def entries(directory):
    return sorted(p for p in directory.iterdir() if ENTRY_NAME.fullmatch(p.name))


def last_used(generation):
    """When the cache last opened `generation`: its stamp's modification time."""
    try:
        seconds = (generation / STAMP_NAME).stat().st_mtime
    except FileNotFoundError:
        return "never"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(seconds))


def generation_of(directory, gen):
    """The generation directory to read under `directory`, a cache root or a generation."""
    if not directory.is_dir():
        raise Failure(f"{directory}: not a directory")
    if GENERATION.fullmatch(directory.resolve().name) or entries(directory):
        if gen:
            raise Failure(f"{directory} is one generation: drop --gen")
        return directory
    found = sorted(
        p for p in directory.iterdir() if GENERATION.fullmatch(p.name) and p.is_dir()
    )
    if gen:
        found = [p for p in found if p.name == gen]
        if not found:
            raise Failure(f"{directory}: no generation {gen}")
    if not found:
        raise Failure(f"{directory}: no generation")
    if len(found) > 1:
        names = "".join(
            f"\n  {p.name}  {len(entries(p))} entries, last used {last_used(p)}" for p in found
        )
        raise Failure(
            f"{directory} holds several generations, each of other code;"
            f" pick one with --gen GENERATION:{names}"
        )
    return found[0]


def list_text(args):
    """The list `list` was asked for, whole."""
    if not MACHINE_NAME.fullmatch(args.name):
        raise Failure(f"--name {args.name!r}: use letters, digits, `.`, `_` and `-`")
    if args.jobs < 1:
        raise Failure("--jobs takes one or more")
    # Checked before the hashing, which can take long.
    if args.out and not pathlib.Path(args.out).parent.is_dir():
        raise Failure(f"--out {args.out}: its directory does not exist")
    directory = pathlib.Path(args.dir) if args.dir else default_root()
    generation = generation_of(directory, args.gen)
    files = entries(generation)
    print(f"{generation}: {len(files)} entries", file=sys.stderr)
    if not files:
        raise Failure("no entry to list")
    results = list(hash_entries(files, args.jobs))
    bad = [error for _, _, error in results if error]
    if bad:
        raise Failure("\n".join(bad))
    machines = sorted({machine for machine, _, _ in results})
    if len(machines) != 1:
        raise Failure(f"entries of several machines: {', '.join(machines)}")
    values = (
        LIST_FORMAT,
        ENTRY_MAGIC.decode("ascii"),
        args.name,
        generation.resolve().name,
        machines[0],
        cpu_model(),
        time.strftime("%Y-%m-%d"),
    )
    text = "".join(f"# {name} {value}\n" for name, value in zip(HEADER_FIELDS, values))
    return text + "".join(f"{row}\n" for row in sorted(row for _, row, _ in results))


def list_entries(args):
    try:
        text = list_text(args)
    except Exception:
        if args.out and os.path.exists(args.out):
            print(f"{args.out}: left as it was, it is not this run's list", file=sys.stderr)
        raise
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
    else:
        sys.stdout.write(text)
    return 0


def read_list(path):
    """A list's header as `{field: value}` and its rows as `{key hash: (payload hash, length,
    label)}`."""
    try:
        data = pathlib.Path(path).read_bytes()
        # Windows PowerShell's `>` writes UTF-16.
        utf16 = data.startswith((b"\xff\xfe", b"\xfe\xff"))
        lines = data.decode("utf-16" if utf16 else "utf-8-sig").splitlines()
    except (OSError, UnicodeError) as e:
        raise Failure(f"{path}: {e}") from e
    if not lines:
        raise Failure(f"{path}: an empty list")
    header = {}
    for name, row in zip(HEADER_FIELDS, lines):
        start = f"# {name} "
        if not row.startswith(start):
            raise Failure(f"{path}: no `{name}` line in its header; make it with `list`")
        header[name] = row.removeprefix(start)
    if len(header) != len(HEADER_FIELDS):
        raise Failure(f"{path}: its header is cut short")
    for name, ours in (("list-format", str(LIST_FORMAT)), ("magic", ENTRY_MAGIC.decode("ascii"))):
        if header[name] != ours:
            raise Failure(f"{path}: {name} {header[name]}, this script reads {ours}")
    rows = {}
    for number, row in enumerate(lines[len(HEADER_FIELDS) :], len(HEADER_FIELDS) + 1):
        fields = row.split("\t")
        if (
            len(fields) != 4
            or not all(re.fullmatch(r"[0-9a-f]{64}", h) for h in fields[:2])
            or not re.fullmatch(r"[0-9]+", fields[2])
        ):
            raise Failure(f"{path}:{number}: not a line `list` prints")
        if fields[0] in rows:
            raise Failure(f"{path}:{number}: the key {fields[0]} is listed twice")
        rows[fields[0]] = tuple(fields[1:])
    if not rows:
        raise Failure(f"{path}: an empty list")
    return header, rows


def greedy_plain(value):
    """Whether a row is of the plain reference's own greedy run, by its label."""
    parts = value[2].split(", ")
    return parts[0] == "plain" and "pick greedy" in parts


def compare(args):
    if len(args.lists) < 2:
        raise Failure("compare takes two or more lists")
    origins, lists = [], []
    for path in args.lists:
        header, rows = read_list(path)
        if any(header["name"] == other["name"] for other in origins):
            raise Failure(f"{path}: a second list named {header['name']}")
        origins.append(header)
        lists.append((header["name"], rows))
    for o in origins:
        print(
            f"{o['name']}: {o['machine']}, cpu {o['cpu']}, generation {o['generation']},"
            f" listed {o['date']}"
        )
    warnings = [
        f"{a['name']} and {b['name']} have the same machine and CPU model:"
        " no proof across machines"
        for a, b in itertools.combinations(origins, 2)
        if (a["machine"], a["cpu"]) == (b["machine"], b["cpu"])
    ]
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    equal = differ = matched = incomplete = greedy_equal = ignored = 0
    for key in sorted(set().union(*(rows for _, rows in lists))):
        held = [(name, rows[key]) for name, rows in lists if key in rows]
        absent = [name for name, rows in lists if key not in rows]
        what = f"{key}  {held[0][1][2]}"
        greedy = greedy_plain(held[0][1])
        same = len({value[:2] for _, value in held}) == 1
        if not same:
            differ += 1
            print(f"differs: {what}")
            for name, value in held:
                print(f"    {name}: payload {value[0]}, {value[1]} bytes")
        if not absent:
            matched += 1
            equal += same
            greedy_equal += greedy and same
        elif args.greedy and not greedy:
            ignored += 1
        else:
            incomplete += 1
            print(f"missing from {', '.join(absent)}: {what}")
    result = (
        f"{equal} equal, {differ} different, {incomplete} missing from a list;"
        f" {matched} in every list"
    )
    passed = matched and not incomplete
    if args.greedy:
        result += (
            f"; {greedy_equal} greedy equal in every list,"
            f" {ignored} other entries not in every list ignored"
        )
        passed = greedy_equal and not incomplete
    print("".join([result, *(f"; WARNING: {warning}" for warning in warnings)]))
    if differ:
        return 1
    return 0 if passed else 2


def show_key(args):
    key, _ = read_entry(args.file)
    sys.stdout.buffer.write(key)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("list", help="hash the keys and payloads of a cache's entries")
    one.add_argument("dir", nargs="?", help="a cache root or one generation directory")
    one.add_argument("--name", required=True, help="the machine's name in `compare`, no host name")
    one.add_argument("--out", metavar="FILE", help="write the list to this file, as UTF-8")
    one.add_argument(
        "--jobs",
        type=int,
        default=min(MAX_DEFAULT_JOBS, os.cpu_count() or 1),
        help="processes that hash (default %(default)s)",
    )
    one.add_argument("--gen", metavar="GENERATION", help="the generation of the root to read")
    one.set_defaults(run=list_entries)
    one = commands.add_parser("compare", help="match two or more lists by key")
    one.add_argument("lists", nargs="+")
    one.add_argument(
        "--greedy",
        action="store_true",
        help="ask only the plain reference's greedy runs to be in every list",
    )
    one.set_defaults(run=compare)
    one = commands.add_parser("key", help="print an entry's key")
    one.add_argument("file")
    one.set_defaults(run=show_key)
    args = parser.parse_args()
    # A list made on Windows is diffed against one made on Linux.
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace", newline="\n")
    sys.stderr.reconfigure(errors="backslashreplace")
    try:
        return args.run(args)
    except (Failure, OSError) as e:
        print(e, file=sys.stderr)
    except Exception as e:  # 1 means a difference was found, so no error may exit with it.
        print(f"unexpected {type(e).__name__}: {e}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
