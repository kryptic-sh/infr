# A paged MoE model could run its one replay plan statically

2026-12-01.

**Kind:** performance lead, not built. A `Graph::replay_only` plan is refused on
a backend that will not replay it (`refuse_replay_only`), so a paged MoE model
builds a fresh graph per token. `execute_static` now lowers a graph the replay
could serve (`graph_decode_refusal` is `None`) in the replay's mode, at the
position read that execute. Such a plan would decode correctly there, without a
rebuild per token. Before lifting the refusal for those graphs, check that
nothing else in the static walk reads a baked position.
