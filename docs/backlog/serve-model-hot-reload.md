# Change the served models on a running server

2027-01-02.

**Asked for by the owner,** for later: reload a model and change which models
`infr serve` and `infr multi` run without a restart. For now the set is declared
at start, and changing it is a restart (owner, 2027-01-02).

It builds on the model manager
([serve-model-manager](../plan/serve-model-manager.md)), which already loads a
declared model when a request needs it and parks one that is idle. It comes
after that plan's M slices. What is missing:

- **Adding, removing and replacing a model** in the manager's table while it
  serves. A request in flight keeps the model it started on; a removed model
  takes no new request, finishes and is parked; a replaced one drops its slots
  and their cached chats. What happens when the new one doesn't fit or doesn't
  load: the old set must go on serving.
- **How it is asked for.** Options: re-read the config's model table on
  `SIGHUP`; a route for it, which needs a key of its own, since a client that
  may chat must not be able to load files; or both. Windows has no `SIGHUP`.
- **Which settings follow** a reload (a model's own table only, or the serve
  keys too), and a clear refusal of the rest.

A fix of its own, whatever comes of this: `SIGHUP` ends the process today
without the GPU drain that `SIGTERM` gets. It should drain too.
