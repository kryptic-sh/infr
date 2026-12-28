#!/usr/bin/env python3
"""Check that a real Claude Code can do a small job against `infr serve`.

A development-time tool, never run by CI. docs/server.md, "Using Claude Code", says how to run it.

    python3 -I scripts/claude-code-check.py [--infr target/release/infr] [--ctx 32768] <model> \\
        [-- <more `infr serve` arguments>]

Exits with 0 when it passed, 1 when it failed (the output says whether the server, the client or
the model did) and 77 when `claude` is not installed. A machine without a GPU can run into the
client's time limit.
"""

import argparse
import ast
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

PASSED, FAILED, SKIPPED = 0, 1, 77
LOAD_TIMEOUT_SECS = 900
CLIENT_TIMEOUT_SECS = 1800  # The CPU takes minutes for the first request alone.
STOP_TIMEOUT_SECS = 45
SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP")  # Windows has no SIGHUP.
# The client keeps its output limit plus about 3,000 tokens of the context free and summarises the
# conversation beyond that. Its default limit puts that point below its own first request in a
# context this small, and it gives up.
CLIENT_MAX_OUTPUT_TOKENS = 4096
CALC = "def add(a, b):\n    return a - b\n"
TEST = "from calc import add\nassert add(2, 3) == 5\n"
# It names the tools: a small model may otherwise answer that it cannot see the files.
PROMPT = (
    "Use the Read tool on test_calc.py and calc.py in the current directory, find out why the "
    "assertion in test_calc.py fails, and fix calc.py with the Edit tool."
)
# A client name for the model: Claude Code treats names starting with `claude-` as its own.
MODEL_ALIAS = "infr-check"
# The server is on loopback: no proxy of the caller's may come between.
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(url, key):
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with HTTP.open(request, timeout=10) as reply:
        return reply.read().decode()


def tail(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-20:])


def client_env(tmp, port, proxy_port, ctx, key):
    """The client's whole environment: nothing of the caller's login or settings is in it."""
    home, temp = os.path.join(tmp, "home"), os.path.join(tmp, "temp")
    env = dict(
        HOME=home,
        USERPROFILE=home,
        APPDATA=os.path.join(home, "appdata"),
        LOCALAPPDATA=os.path.join(home, "localappdata"),
        TEMP=temp,
        TMP=temp,
        TMPDIR=temp,
        CLAUDE_CODE_TMPDIR=temp,  # macOS would use /tmp.
        CLAUDE_CONFIG_DIR=os.path.join(tmp, "config"),
        ANTHROPIC_BASE_URL=f"http://127.0.0.1:{port}",
        ANTHROPIC_API_KEY=key,
        ANTHROPIC_MODEL=MODEL_ALIAS,
        ANTHROPIC_DEFAULT_HAIKU_MODEL=MODEL_ALIAS,
        CLAUDE_CODE_MAX_CONTEXT_TOKENS=str(ctx),
        CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(CLIENT_MAX_OUTPUT_TOKENS),
        API_TIMEOUT_MS=str(CLIENT_TIMEOUT_SECS * 1000),
        CLAUDE_STREAM_IDLE_TIMEOUT_MS=str(CLIENT_TIMEOUT_SECS * 1000),
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        DISABLE_UPDATES="1",
        HTTPS_PROXY=f"http://127.0.0.1:{proxy_port}",
        HTTP_PROXY=f"http://127.0.0.1:{proxy_port}",
        NO_PROXY="127.0.0.1,localhost",
    )
    keep = ["PATH"]
    if os.name == "nt":
        keep += ["SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE", "PATHEXT"]
        keep += ["CLAUDE_CODE_GIT_BASH_PATH"]
    env.update({name: os.environ[name] for name in keep if name in os.environ})
    return env


def run_client(command, env, tmp, on_timeout=lambda: None):
    """The exit code (None on a timeout), stdout and stderr of `command`, run in the work dir.

    `on_timeout` is called while a client that ran out of time still runs.
    """
    out, err = os.path.join(tmp, "client.out"), os.path.join(tmp, "client.err")
    with open(out, "wb") as o, open(err, "wb") as e:
        child = subprocess.Popen(
            command,
            cwd=os.path.join(tmp, "work"),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=o,
            stderr=e,
            start_new_session=True,
        )
        try:
            code = child.wait(CLIENT_TIMEOUT_SECS)
        except subprocess.TimeoutExpired:
            code = None
            on_timeout()
        finally:
            # The whole tree: an npm install of the client is a shim with a child of its own.
            if os.name != "nt":
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):  # macOS raises the second.
                    pass  # Nothing of the group is left.
            elif child.poll() is None:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)], capture_output=True)
            child.wait()
    with open(out, encoding="utf-8", errors="replace") as o:
        return code, o.read(), tail(err)


def is_fixed(path):
    """Whether `add` returns the sum of its two parameters. Nothing of the file is run."""
    try:
        with open(path, encoding="utf-8") as f:
            body = ast.parse(f.read()).body
        (add,) = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == "add"]
        (step,) = add.body[1:] if ast.get_docstring(add) is not None else add.body
        x, y = (p.arg for p in add.args.args)
        sums = (ast.parse(f"return {a} + {b}").body[0] for a, b in ((x, y), (y, x)))
        return ast.dump(step) in map(ast.dump, sums)
    except (OSError, SyntaxError, ValueError):
        return False


def server_state(port, key):
    """The request counts of `/metrics` and None, or None and why there are none."""
    try:
        lines = get(f"http://127.0.0.1:{port}/metrics", key).splitlines()
    except urllib.error.HTTPError as error:
        return None, f"it answered HTTP {error.code} to the check's own request"
    except OSError:
        return None, "it no longer answers"
    counts = dict(line.rsplit(" ", 1) for line in lines if not line.startswith("#"))
    requests = sum(float(counts[f'infr_requests_total{{result="{r}"}}']) for r in ("ok", "error"))
    cancelled = float(counts['infr_requests_total{result="cancelled"}'])
    unfinished = sum(float(counts[f"infr_requests_{g}"]) for g in ("running", "waiting"))
    return {
        "requests": requests + cancelled + unfinished,
        "unanswered": cancelled + unfinished,
        "error": float(counts['infr_requests_total{result="error"}']),
        "cached": float(counts["infr_prompt_tokens_cached_total"]),
    }, None


def wait_for_health(server, port, key):
    deadline = time.monotonic() + LOAD_TIMEOUT_SECS
    while server.poll() is None and time.monotonic() < deadline:
        try:
            get(f"http://127.0.0.1:{port}/health", key)
            return server.poll() is None
        except OSError:
            time.sleep(0.5)
    return False


def stop(server):
    server.terminate()
    try:
        server.wait(STOP_TIMEOUT_SECS)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def verdict(ok, what):
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    return ok


def check(args, claude, tmp, serve_args):
    for name in ("config", "home", "temp", "work"):
        os.mkdir(os.path.join(tmp, name))
    for name, text in (("calc.py", CALC), ("test_calc.py", TEST)):
        with open(os.path.join(tmp, "work", name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    # The proxy's port is bound and never listening, so every connection to it is refused.
    with socket.socket() as proxy, socket.socket() as free:
        proxy.bind(("127.0.0.1", 0))
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
        free.close()
        key = secrets.token_hex(16)
        env = client_env(tmp, port, proxy.getsockname()[1], args.ctx, key)
        code, stdout, stderr = run_client([claude, "--version"], env, tmp)
        if code != 0:
            print(f"the client failed: `claude --version` exited with {code}\n{stderr}")
            return FAILED
        model = os.path.basename(args.model) if os.path.exists(args.model) else args.model
        print(f"client: {stdout.strip()}\nmodel: {model}")

        log = os.path.join(tmp, "server-output.txt")
        server_env = dict(os.environ)
        server_env["INFR_API_KEYS"] = key  # In place of any the user's config file sets.
        serve = [args.infr, "serve", args.model, "--addr", f"127.0.0.1:{port}"]
        serve += ["--ctx", str(args.ctx), "-n", "1", *serve_args]
        with open(log, "wb") as out:
            started = time.monotonic()
            server = subprocess.Popen(
                serve, env=server_env, stdout=out, stderr=out, start_new_session=True
            )
        try:
            if not wait_for_health(server, port, key):
                print(f"the server failed: it did not get ready\n{tail(log)}")
                return FAILED
            print(f"server ready after {time.monotonic() - started:.0f} s")
            # Safe mode: no CLAUDE.md, memory, skills, plugins, hooks, agents or MCP servers.
            command = [claude, "--safe-mode", "-p", PROMPT]
            command += ["--output-format", "json", "--permission-mode", "acceptEdits"]
            # `acceptEdits` lets some shell commands through; the model gets no shell at all.
            command += ["--disallowedTools=Bash,PowerShell", "--max-turns", "12"]
            started = time.monotonic()
            state = []  # Taken before a kill, which would cancel what the server still works on.
            code, stdout, stderr = run_client(
                command, env, tmp, lambda: state.append(server_state(port, key))
            )
            elapsed = time.monotonic() - started
            counts, problem = state[0] if state else server_state(port, key)
        finally:
            stop(server)

    try:
        reply = json.loads(stdout)
        usage = reply["usage"]
    except (ValueError, KeyError, TypeError):
        reply, usage = {}, {}
    print(
        f"client ran {elapsed:.0f} s, {reply.get('num_turns', '?')} turns; tokens: "
        f"{usage.get('input_tokens', '?')} read, {usage.get('cache_read_input_tokens', '?')} "
        f"from cache, {usage.get('output_tokens', '?')} written"
    )
    ended = verdict(
        code == 0 and bool(reply) and not reply.get("is_error"),
        "the client ended without an error",
    )
    if not ended:
        how = "timed out" if code is None else f"exit code {code}"
        print(f"{how}: {str(reply.get('result') or reply.get('subtype') or stderr)[:2000]}")
    fixed = verdict(is_fixed(os.path.join(tmp, "work", "calc.py")), "calc.py has the expected fix")

    server_ok = verdict(counts is not None, f"the server answers{f': {problem}' if problem else ''}")
    too_long = 0
    if server_ok:
        with open(log, encoding="utf-8", errors="replace") as f:
            # The server's words for a prompt that does not fit, which is not its failure. It needs
            # that line in the log; without it the verdict falls back to "the server failed".
            too_long = f.read().count("maximum context length is")
        refused = counts["error"] > too_long or (reply.get("api_error_status") and not too_long)
        server_ok = verdict(not refused, "the server refused or failed no request")
        print(
            f"--   prompt tokens read from the prefix cache: {counts['cached']:.0f} "
            "(a CPU keeps none, and some models cannot reuse a prefix)"
        )
    if not server_ok:
        print(f"FAILED: the server failed\n{tail(log)}")
    elif not counts["requests"]:
        print("FAILED: the client never asked the server")
    elif ended and fixed:
        print("passed")
        return PASSED
    elif too_long:
        print("FAILED: the context is too small for this conversation: pass a larger --ctx")
    elif reply.get("subtype") == "error_max_turns":
        print("FAILED: the model didn't do the job in the turns it had (the server did its part)")
    elif "output token maximum" in str(reply.get("result")):  # The client's documented words.
        print("FAILED: the model didn't do the job: a reply ran into the client's output limit")
    elif code is None and counts["unanswered"]:
        print("FAILED: the server did not answer in time (a CPU needs minutes a turn)")
    elif not ended and counts["unanswered"]:
        print("FAILED: the client ended with an error, with a request still open")
    elif not ended:
        print("FAILED: the client ended with an error (the server did its part)")
    else:
        print("FAILED: the model didn't do the job (the server did its part)")
    return FAILED


def stop_on_signal(number, _):
    # A second signal would break off the clean-up that the first one starts.
    for name in SIGNALS:
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    raise SystemExit(128 + number)


def main():
    sys.stdout.reconfigure(errors="backslashreplace")  # A console may not be UTF-8.
    argv, serve_args = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, serve_args = argv[:at], argv[at + 1 :]
    parser = argparse.ArgumentParser(
        epilog="Arguments after `--` go to `infr serve`. A machine without a GPU can run into the "
        f"client's time limit of {CLIENT_TIMEOUT_SECS // 60} minutes."
    )
    parser.add_argument("model", help="what `infr serve` takes: a file or org/repo[:quant]")
    parser.add_argument("--infr", default="target/release/infr", help="the infr binary")
    parser.add_argument("--ctx", type=int, default=32768, help="context tokens of the one slot")
    parser.add_argument("--keep", action="store_true", help="keep the temporary directory")
    args = parser.parse_args(argv)

    claude = shutil.which("claude")
    if claude is None:
        print("skipped: `claude` is not on PATH")
        return SKIPPED
    claude = os.path.abspath(claude)  # It is run from the work directory.
    # A path to a file, as Windows needs it absolute to add `.exe`; a bare name is left to PATH.
    infr = os.path.abspath(args.infr) if os.path.dirname(args.infr) else args.infr
    try:
        version = subprocess.run(
            [infr, "--version"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"the server failed: cannot run {args.infr}: {error}")
        return FAILED
    print(version.stdout.strip())

    # Stop the server and the client on the way out. An ignored signal (`nohup`) stays ignored.
    for name in SIGNALS:
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, stop_on_signal)
    args.infr = infr
    tmp = tempfile.mkdtemp(prefix="infr-claude-check-")
    try:
        return check(args, claude, tmp, serve_args)
    finally:
        if args.keep:
            print(f"kept: {tmp}")
        else:
            # On Windows a client that was just killed can hold its working directory for a moment.
            deadline = time.monotonic() + 5
            shutil.rmtree(tmp, ignore_errors=True)
            while os.path.exists(tmp) and time.monotonic() < deadline:
                time.sleep(0.2)
                shutil.rmtree(tmp, ignore_errors=True)
            if os.path.exists(tmp):
                print(f"could not delete {tmp}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
