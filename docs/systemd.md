# systemd socket activation

On Linux, systemd can own infr's listening socket and start `infr serve` with
that socket already open. The socket may be a TCP port or a filesystem
Unix-domain socket. The first request waits while the model loads. With
`serve.idle_exit_secs` at `0` (the default) the process stays up until it is
stopped. Set `INFR_SERVE_IDLE_EXIT_SECS` to give the model back after that many
quiet seconds; the next connection starts it again. A request that is still
generating, including one whose client already hung up, keeps it up. The
variable goes in the service unit, for example in a drop-in opened with
`systemctl --user edit infr.service`:

```ini
[Service]
Environment=INFR_SERVE_IDLE_EXIT_SECS=600
```

Socket activation is Linux-only. On any other platform, a `LISTEN_PID` that
names this process is an error. An unset or foreign `LISTEN_PID`, like a
`LISTEN_PIDFDID` naming another process, means "no inherited socket", and infr
binds `--addr` as usual. Without systemd, `--addr unix:/path` opens a Unix
socket too ([server.md](server.md#unix-socket)).

## Install user units

The single-model units in [`pkg/systemd`](../pkg/systemd/) (`infr.socket`,
`infr.service`) run as your user and listen only on `127.0.0.1:8080`. Install
infr and pull your model before enabling the socket:

```bash
infr pull YOUR_MODEL_ID
mkdir -p ~/.config/systemd/user
cp pkg/systemd/infr.socket pkg/systemd/infr.service ~/.config/systemd/user/
```

Edit `~/.config/systemd/user/infr.service`: replace `REPLACE_WITH_MODEL_ID` with
your model ID or an absolute GGUF path, and change `%h/.local/bin/infr` to the
absolute path of your binary if needed. You can add normal serve options such as
`--ctx 8k` or `--parallel 2`.

Use your usual `~/.config/infr/config.toml` for backend, device, and API-key
settings. The service does not inherit every environment variable from your
interactive shell; put required variables in the service's `Environment=` or an
`EnvironmentFile=`.

Then enable the **socket**, not the service:

```bash
systemctl --user daemon-reload
systemctl --user enable --now infr.socket
curl http://127.0.0.1:8080/health
systemctl --user status infr.socket infr.service
journalctl --user -u infr.service -f
```

Stop any existing server using the same port or path first. Change
`ListenStream=` in `infr.socket` to use another port or a socket path; the
inherited socket takes precedence over `--addr`. Apply the change by stopping
the service and restarting the socket after `daemon-reload`.

## One socket per model (template units)

When several models should start independently, use the template units
`infr@.socket` and `infr@.service`. The instance name becomes part of the socket
path and selects an environment file under `$XDG_CONFIG_HOME` (or `~/.config`),
which survives a reboot. `$XDG_RUNTIME_DIR` does not.

```bash
mkdir -p "${XDG_CONFIG_HOME:-$HOME/.config}/infr" ~/.config/systemd/user
cp pkg/systemd/infr@.socket pkg/systemd/infr@.service ~/.config/systemd/user/
printf 'MODEL=%s\n' YOUR_MODEL_ID > "${XDG_CONFIG_HOME:-$HOME/.config}/infr/YOUR_NAME.env"
systemctl --user daemon-reload
systemctl --user enable --now infr@YOUR_NAME.socket
curl --unix-socket "$XDG_RUNTIME_DIR/infr/YOUR_NAME.sock" http://localhost/health
```

The socket is `%t/infr/%i.sock`, mode `0600`, owned by your user. `MODEL` is the
variable the template's `ExecStart` expands. It is not an `INFR_` setting: infr
never reads it. The service requires that file, so a missing one stops it
instead of starting `infr serve` with an empty model. As above, enable the
**socket**, not the service.

User units normally stop when the user manager exits. If the server must remain
available while you are logged out, enable lingering for your user:

```bash
loginctl enable-linger "$USER"
```

To stop serving, stop both units; stopping only the service leaves the socket
able to activate it again:

```bash
systemctl --user disable --now infr.socket
systemctl --user stop infr.service
```

## Listen on a Unix socket

`ListenStream=` also accepts a filesystem Unix-domain socket path. In a user
unit `%t` is `$XDG_RUNTIME_DIR`:

```ini
# infr.socket
ListenStream=%t/infr.sock
SocketMode=0600
```

`SocketMode=0600` is what keeps other users off the socket. Abstract-namespace
sockets (a path with a leading NUL) have no filesystem mode, and infr refuses
them. `infr.service` needs no change. Point the client at the path:

```bash
curl --unix-socket "$XDG_RUNTIME_DIR/infr.sock" http://localhost/v1/models
```

A keyless Unix listener keeps the loopback `Host` policy: `localhost`,
`127.0.0.1` and `[::1]` pass, and any other name is a `403` unless
`serve.allowed_hosts` lists it. That includes a name under `localhost`:
`app.localhost` needs `serve.allowed_hosts` like any other. `curl --unix-socket`
sends `Host: localhost`, which passes. An explicit allow-list still applies, and
so does `*` to turn the check off. See [config.md](config.md).

To let another user or a group connect, set `SocketMode=` and `SocketGroup=` in
the socket unit. Neither can open the way to a `%t` socket: `$XDG_RUNTIME_DIR`
is normally `0700`, so a socket under it is unreachable for anyone but your user
whatever its own mode. Put the socket in a directory the group can reach instead
(a system socket unit's `ListenStream=/run/infr/infr.sock`, with
`DirectoryMode=` for the directory systemd creates) if other users must connect.

## Unit requirements

- Use `Accept=no`: infr serves every connection on one shared listener.
- Pass exactly one listening stream socket: TCP on IPv4 or IPv6, or a filesystem
  Unix-domain socket. Several listeners are rejected.
- `NonBlocking=yes` belongs in the service. infr also sets nonblocking mode when
  it imports the listener.
- Use `Restart=on-failure`, not `always`. A clean exit should stay stopped until
  another connection arrives.
