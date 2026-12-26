# Collect the driver and tool faults in `docs/known-issues.md`

2026-12-27.

The organisation rules ("Known issues" in [`AGENTS.md`](../../AGENTS.md)) ask
for one file that lists the faults we meet and cannot fix: compilers, drivers,
operating systems, CI runners, dependencies. infr has none yet. What it knows is
spread over `AGENTS.md` ("Lessons learned"), `docs/internals/`,
`docs/perf/playbook.md`, `docs/testing/` and backlog items, so somebody who
meets a symptom cannot search for it in one place.

What it would take:

- Each machine lists the faults of its own drivers and tools, with the versions
  it has seen: RADV and AMD Windows (the RX 9060 XT machines, mxaddict-pc), ANV
  and NVIDIA (the laptop), Metal and the macOS runners from the docs.
- One session writes the entries in the rules' form, moves what is only such a
  fault out of the topic docs, and links the rest. An entry says what was seen
  and what is only inferred.
- `docs/README.md` lists the file, and infr's own part of `AGENTS.md` says to
  read it when a build, a link, a driver or CI fails in a way our code does not
  explain.
