# `infr serve` can't open a Unix socket by itself

2027-01-02.

**Tag:** server · CLI

Wanted by the owner, at low priority: behind accuracy and speed work.

`--addr` of `infr serve` and `infr multi` takes a TCP address only
(`Listen::resolve` parses a `SocketAddr`). A filesystem Unix socket works only
when systemd opens it and passes it in ([systemd.md](../systemd.md)), so not on
macOS, and not without a unit file.

**What it would take:** `--addr unix:/path/to.sock`. The server already answers
on such a listener (`serve_unix` in `infr-server`, `host::Bind::Unix` for the
`Host` check), so what is missing is opening it:

- a third arm of `Listen` with the path, which must be absolute; a clear error
  on Windows;
- file permissions for the owner only, set so that the socket is never open to
  others in between;
- a socket file left by a crash is replaced, but one a live server answers on is
  an error, as is any other kind of file;
- the file is removed on a clean exit, idle exit included, and only if it is
  still the one this process made;
- the banner, `docs/server.md` and `docs/systemd.md`. `infr launch` keeps its
  loopback port, since the harnesses expect an `http://` address.

**Tests:** a request over the socket; the mode of the file; the stale, live and
foreign file cases; removal on exit.
