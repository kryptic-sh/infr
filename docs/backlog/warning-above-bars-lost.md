# A warning written above the progress bars can be erased

2027-01-02.

`progress::above_bars` clears the bars and lets its caller write, without
holding them off. One that redraws meanwhile shares the written line, and with
two or more bars the redraw after that can erase it. `indicatif`'s `suspend`
would hold them off, and is not used: it panics on a terminal write that fails.

**Open:** a way to write a `tracing` event while the bars are held, for example
by formatting it first and handing it to `MultiProgress::println`.
