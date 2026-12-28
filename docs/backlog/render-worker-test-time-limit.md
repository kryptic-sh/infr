# A template test hits the render limit on a busy machine

2026-12-28.

`a_template_that_ends_its_process_is_an_error_of_that_render`
(`infr-chat/tests/render_worker.rs`) failed once on a laptop at a load of about
20: it ran into the 60 s limit of a render, after 89 s in all. Alone it takes
10.8 s there.

It should not depend on the machine's load: find what takes 10 s in it (most
likely starting the worker process several times), or give the test a limit of
its own.
