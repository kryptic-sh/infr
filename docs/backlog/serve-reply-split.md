# Split `serve/reply.rs`: preparing a request and running its reply

2026-12-28.

`crates/infr-cli/src/cmd/serve/reply.rs` has passed 1,000 lines and holds two
responsibilities. `prepare` turns a request into a prompt and a plan (the fold
of system messages, the reasoning asked for, the constraints, and what each
refusal says). `run_prepared` and what it calls generate and split the reply.
`Prepared` is all that passes between them, so the seam is there. A move, in a
slice of its own. `ConstrainedReply` has its own module, `serve/constrained.rs`;
the split between the two remains.
