//! `infr run`: one reply, or the REPL.

use crate::*;

/// Streams generated text through THE shared reasoning splitter (`infr_chat::ChatStream` — the
/// same one `infr serve` emits OpenAI deltas from), dimming the reasoning so it's visually
/// distinct from the answer. Because run and serve consume one splitter, every thinking model is
/// exposed identically on both surfaces — a new reasoning format lands in `infr-chat` once. On a
/// non-TTY the raw model text passes through untouched (markers preserved for piped output).
struct ThinkRender {
    split: infr_chat::ChatStream,
    in_think: bool,
    tty: bool,
}
impl ThinkRender {
    /// `thinking` is whether thinking is on for the turn, as its prompt was rendered
    /// ([`infr_chat::thinking_enabled`]).
    fn new(thinking: bool) -> Self {
        use std::io::IsTerminal;
        Self {
            split: infr_chat::ChatStream::new(None, thinking),
            in_think: false,
            tty: std::io::stdout().is_terminal(),
        }
    }
    fn feed(&mut self, delta: &str) {
        use std::io::Write;
        if !self.tty {
            // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
            // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
            print!("{delta}");
            let _ = std::io::stdout().flush();
            return;
        }
        let in_think = &mut self.in_think;
        self.split.push(delta, &mut |d| Self::render(d, in_think));
        let _ = std::io::stdout().flush();
    }
    fn finish(&mut self) {
        use std::io::Write;
        if self.tty {
            let in_think = &mut self.in_think;
            self.split.finish(&mut |d| Self::render(d, in_think));
            if *in_think {
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                print!("[0m");
                self.in_think = false;
            }
        }
        // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
        // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        println!();
        let _ = std::io::stdout().flush();
    }
    /// Style transitions ride the delta KIND: entering Reasoning dims+italicizes, entering
    /// Content resets. The splitter already stripped the markers.
    fn render(d: infr_chat::Delta, in_think: &mut bool) {
        match d {
            infr_chat::Delta::Reasoning(t) => {
                if !*in_think {
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                    // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                    print!("[2;3m");
                    *in_think = true;
                }
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                print!("{t}");
            }
            infr_chat::Delta::Content(t) => {
                if *in_think {
                    // Close the dim reasoning with a blank line: `<think>` models emit their own
                    // whitespace around `</think>`, but channel-format models (diffusion-gemma,
                    // E2B) end reasoning at a bare `<channel|>` — without this the answer renders
                    // GLUED to the last thinking line ("…clearly.The capital of France is Paris.").
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                    // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                    print!("[0m\n\n");
                    *in_think = false;
                    // The splitter strips markers, not whitespace: a think-model's own newline
                    // after `</think>` shouldn't stack a third blank line on top of ours.
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                    // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                    print!("{}", t.trim_start_matches('\n'));
                    return;
                }
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                print!("{t}");
            }
            infr_chat::Delta::ToolCall { .. } => {}
            infr_chat::Delta::Logprob(_) => {}
        }
    }
}

pub fn cmd_run(
    model: &str,
    message: Option<&str>,
    diffusion_visual: &str,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    use std::io::Write;
    let (gguf, tok) = resolve(model, cfg)?;
    // Stamped next to the mapping it guards, then checked before every turn below.
    let watch = infr_llama::WeightWatch::open_model(&gguf)?;
    // diffusion-gemma (block text-diffusion, Phase 3 — docs/models/diffusion-gemma.md): a cheap arch peek
    // (no full SeamModel load) so the default token budget below and the ChatModel selection further
    // down can both branch on it. -n/max_new drives `blocks = ceil(n_predict / canvas_length)`
    // (256-token canvas) rather than autoregressive tokens, so the AR default of 2048 would run 8
    // whole blocks for a "Hi" reply; 1024 (4 blocks) is the same order of magnitude as a normal
    // chat reply and still overridable via INFR_MAX_NEW.
    let is_dg = infr_llama::diffusion::is_diffusion_gemma(&gguf);
    // Generation ceiling per reply (a turn also caps to remaining context). High enough for long
    // answers (lists/stories); override with `--max-new` / `sampling.max_new` / INFR_MAX_NEW.
    //
    // The knob has TWO defaults on this path — 2048 autoregressive, 1024 for diffusion-gemma — and
    // `SamplingCfg::default()` can only carry one, so the fallback stays HERE (R5) and `specified`
    // decides which side to take. That is exactly what the transitional env bridge used to encode
    // by publishing `INFR_MAX_NEW` only when a layer had named it.
    let max_new = if specified.is_path_set("sampling.max_new") {
        cfg.sampling.max_new
    } else if is_dg {
        1024
    } else {
        2048
    };

    // Multi-GPU PIPELINE (layer-split): `INFR_PIPELINE=Vulkan0,Vulkan1` splits ONE model's layers
    // across the listed devices (weights + KV per-layer resident on their device, the residual
    // handed across the boundary). One-shot (a single message), dense models only — a capacity
    // path (run a model too big for one device), byte-identical to single-device. Unset ⇒ the
    // normal persistent-session chat below (byte-for-byte unchanged).
    if let Some(devices) = infr_llama::seam::pipeline_devices(cfg).map(<[usize]>::to_vec) {
        let Some(msg) = message else {
            anyhow::bail!(
                "INFR_PIPELINE runs one-shot: pass a message, e.g. \
                 INFR_PIPELINE=Vulkan0,Vulkan1 infr run {model} \"your prompt\""
            );
        };
        if is_dg || !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
            anyhow::bail!("INFR_PIPELINE is a Vulkan dense path — not compatible with INFR_DEV=cpu / INFR_DEV=metal / diffusion-gemma");
        }
        let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg)?;
        let rendered = loaded.render_chat(msg)?;
        let out = checked_one_shot(&watch, || {
            loaded.generate_dense_vulkan_pipeline(&devices, &rendered, max_new)
        })?;
        // print-ok: program OUTPUT — the one-shot generated text, the point of the command.
        println!("{out}");
        return Ok(());
    }

    // Multi-GPU TENSOR PARALLELISM: `INFR_TENSOR_PARALLEL=Vulkan0,Vulkan1` SHARDS each layer's weight
    // matrices across the listed devices (column-parallel q/k/v/gate/up, row-parallel o/down) with a
    // P2P all-reduce per attention + per FFN — the single-stream decode speedup (splits the weight
    // GEMV). One-shot, dense models only; output equals single-device to reduction-order tolerance.
    // Unset ⇒ the normal persistent-session chat below (byte-for-byte unchanged).
    if let Some(devices) = infr_llama::seam::tensor_parallel_devices(cfg).map(<[usize]>::to_vec) {
        let Some(msg) = message else {
            anyhow::bail!(
                "INFR_TENSOR_PARALLEL runs one-shot: pass a message, e.g. \
                 INFR_TENSOR_PARALLEL=Vulkan0,Vulkan1 infr run {model} \"your prompt\""
            );
        };
        if is_dg || !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
            anyhow::bail!("INFR_TENSOR_PARALLEL is a Vulkan dense path — not compatible with INFR_DEV=cpu / INFR_DEV=metal / diffusion-gemma");
        }
        let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg)?;
        let rendered = loaded.render_chat(msg)?;
        let out = checked_one_shot(&watch, || {
            loaded.generate_dense_vulkan_tp(&devices, &rendered, max_new)
        })?;
        // print-ok: program OUTPUT — the one-shot generated text, the point of the command.
        println!("{out}");
        return Ok(());
    }

    // Multi-GPU EXPERT PARALLELISM (MoE): `INFR_EXPERT_PARALLEL=Vulkan0,Vulkan1` SPLITS the model's
    // experts across the listed devices (rank r owns experts [r·E/W, (r+1)·E/W)); the router +
    // attention run replicated on every rank, each computes only its band's experts, and one P2P
    // all-reduce per MoE layer combines the partial expert outputs — a capacity split + parallel
    // expert compute. One-shot, MoE models only; output equals single-device to reduction-order
    // tolerance. Unset ⇒ the normal persistent-session chat below (byte-for-byte unchanged).
    if let Some(devices) = infr_llama::seam::expert_parallel_devices(cfg).map(<[usize]>::to_vec) {
        let Some(msg) = message else {
            anyhow::bail!(
                "INFR_EXPERT_PARALLEL runs one-shot: pass a message, e.g. \
                 INFR_EXPERT_PARALLEL=Vulkan0,Vulkan1 infr run {model} \"your prompt\""
            );
        };
        if is_dg || !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
            anyhow::bail!("INFR_EXPERT_PARALLEL is a Vulkan MoE path — not compatible with INFR_DEV=cpu / INFR_DEV=metal / diffusion-gemma");
        }
        let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg)?;
        let rendered = loaded.render_chat(msg)?;
        let out = checked_one_shot(&watch, || {
            loaded.generate_moe_vulkan_ep(&devices, &rendered, max_new)
        })?;
        // print-ok: program OUTPUT — the one-shot generated text, the point of the command.
        println!("{out}");
        return Ok(());
    }

    // Build the per-backend generation primitive (`ChatModel`) — the ONE `build_chat_model` funnel
    // shared with `cmd_serve` (DG→Metal→CPU→Vulkan by the env-selected backend) — then wrap it in
    // the ONE shared `Chat` (infr_llama::model) that owns history + `<think>`-stripping and drives
    // the single REPL below. Every backend does history-based multi-turn; qwen35 (Qwen3.5) rides
    // the SAME standard `ChatModel` structs (issue #30). Model-aware chat sampling first (arch-family
    // table, generation_config sibling, then the GGUF's `general.sampling.*` keys; a user
    // `--temp`/`--top-k`/`--top-p` already in the env wins).
    let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
    let mut model = build_chat_model(&gguf, tok.as_deref(), is_dg, &cfg)?;
    // Compile the lazily-built pipelines NOW (like `serve` does before its first request) so the
    // first turn's reported prefill rate measures prefill, not one-time pipeline builds — a cold
    // diffusion-gemma prefill measured 26 t/s vs 1424 t/s warm, all compile.
    model.warmup()?;
    let mut chat = infr_llama::chat::Chat::new(model, infr_chat::thinking_enabled(&cfg));
    // Live denoise canvas view (diffusion-gemma only — see `DiffusionVisual`'s doc); `None` when
    // unset/not-DG/not-a-tty leaves `run_chat_turn` on the exact pre-existing `chat.turn` path.
    let mut visual = if is_dg {
        DiffusionVisual::new(&gguf, diffusion_visual, &cfg)?
    } else {
        None
    };

    // One-shot (a message) or an interactive multi-turn REPL (every backend now supports it).
    if let Some(m) = message {
        run_chat_turn(
            &mut chat,
            m,
            max_new,
            visual.as_mut(),
            &watch,
            infr_chat::thinking_enabled(&cfg),
        )?;
        return Ok(());
    }
    loop {
        match chat.repl_status() {
            // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
            // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
            Some(s) => print!("\n[{s}] > "),
            // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
            // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
            None => print!("\n> "),
        }
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if read_line_interruptible(&mut line)? == 0 {
            break; // EOF, or a signal arrived while we sat at the prompt
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if matches!(line, "exit" | "quit" | ":q" | ":quit") {
            break;
        }
        if let Err(e) = run_chat_turn(
            &mut chat,
            line,
            max_new,
            visual.as_mut(),
            &watch,
            infr_chat::thinking_enabled(&cfg),
        ) {
            // A shutdown-aborted turn reports the abort as an error; don't print it as a failure,
            // just leave the REPL (main then exits 130/143).
            if !infr_core::shutdown::shutdown_requested() {
                // print-ok: the REPL's reply to a failed turn, not a diagnostic about the process — kept
                // unprefixed so it reads like a shell reporting a failed command.
                eprintln!("error: {e}");
            }
        }
        if infr_core::shutdown::shutdown_requested() {
            break;
        }
    }
    Ok(())
}

/// Run a one-shot generation between two checks of the weight files, as [`run_chat_turn`] does
/// around a turn: its output is returned only if both pass, so a reply that may have been read out
/// of a mapping that no longer matches its file is an error and is never printed.
fn checked_one_shot<T>(
    watch: &infr_llama::WeightWatch,
    generate: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    watch.check()?;
    let out = generate()?;
    watch.check()?;
    Ok(out)
}

/// `read_line` that gives up when a signal has latched the shutdown.
///
/// `Stdin::read_line` cannot: `BufRead::read_until` swallows `EINTR` and re-issues the `read`, so a
/// Ctrl-C at an IDLE chat prompt would leave the latch set but the process parked on the terminal
/// until the user pressed Enter. Reading fd 0 directly lets the `EINTR` (the handler installs
/// without `SA_RESTART`) come back to us, where we check the latch and return EOF. On a Windows
/// console the seam does the same with `ReadConsoleW`'s aborted read (see
/// [`infr_plat::stdin::read_byte`]).
///
/// Byte-at-a-time so no input past the newline is ever consumed (nothing else in the process reads
/// stdin, but over-reading a pipe would silently eat the next prompt). One syscall per typed
/// character is free at human speed.
///
/// Returns bytes read (0 = EOF or shutdown), like `read_line`.
fn read_line_interruptible(line: &mut String) -> anyhow::Result<usize> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        if infr_core::shutdown::shutdown_requested() {
            return Ok(0);
        }
        match infr_plat::stdin::read_byte() {
            Ok(None) => break, // EOF
            Ok(Some(b)) => {
                buf.push(b);
                if b == b'\n' {
                    break;
                }
            }
            // A signal arrived: the latch check at the top of the loop decides what to do about
            // it. Unix and a Windows console produce this; redirected input cannot — see the seam's
            // docs.
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    line.push_str(&String::from_utf8_lossy(&buf));
    Ok(buf.len())
}

/// Run one chat turn through the shared [`infr_llama::chat::Chat`]: stream pieces via the `<think>` renderer, then
/// print the prefill/decode stats line. `visual: Some` (diffusion-gemma, `INFR_DIFFUSION_VISUAL`
/// set, stdout a tty) drives the turn through `turn_with_step_hook` instead, so the live canvas
/// view redraws in a reserved terminal region while a block denoises; `None` is the exact
/// pre-existing `chat.turn` call, byte-for-byte.
///
/// `on_piece` now fires once PER FINISHED BLOCK (`DiffusionGemmaChat::generate_impl` streams each
/// block's committed text through the shared detok as soon as `diffusion_generate`'s `on_block`
/// hands it over — see that fn's doc), not once for the whole reply at turn end. So each call
/// erases whatever live region is currently reserved (`DiffusionVisual::end`, a no-op if none is —
/// e.g. before the very first block), which lets the just-finished block's text print normally
/// and PERMANENTLY via `render.feed` right where the region's cursor was left, scrolling up
/// naturally like any other transcript text. `DiffusionVisual::step` then lazily reserves a FRESH
/// region below that printed text the next time a block starts denoising — so the live-updating
/// region only ever shows the CURRENT in-progress block, never a finished one.
fn run_chat_turn(
    chat: &mut infr_llama::chat::Chat,
    message: &str,
    max_new: usize,
    visual: Option<&mut DiffusionVisual>,
    watch: &infr_llama::WeightWatch,
    thinking: bool,
) -> anyhow::Result<()> {
    // Checked at BOTH ends of the turn, and the two catch different things. Before: a REPL session
    // outlives any number of things happening to the model file, so turn five must not be answered
    // out of a mapping that stopped matching after turn two. After: one turn can generate for
    // minutes, and a change landing inside that window would otherwise go unmentioned until the
    // next turn — or, for a one-shot `infr run`, never.
    watch.check()?;
    let mut render = ThinkRender::new(thinking);
    let stats = match visual {
        Some(v) => {
            // Both closures below only need transient access (never concurrently — generation is
            // single-threaded and `on_step`/`on_piece` never interleave), so a `RefCell` lets them
            // share `v` without two simultaneous `&mut` captures.
            let visual = std::cell::RefCell::new(v);
            // Buffer the streamed pieces instead of feeding ThinkRender per block: the
            // template-aware rendering (think/channel-marker handling) only formats correctly
            // over the COMPLETE response — per-block feeding split markers across pieces and
            // broke the formatting (user report). The live region is the in-progress display;
            // the one-shot render below is the permanent transcript.
            let buffered = std::cell::RefCell::new(String::new());
            let mut on_piece = |p: &str| {
                buffered.borrow_mut().push_str(p);
            };
            let mut on_step =
                |view: infr_llama::diffusion::StepView| visual.borrow_mut().step(view);
            let result =
                chat.turn_with_step_hook(message, max_new, &mut on_piece, Some(&mut on_step));
            // Erase the live region first, then render the whole response through the
            // template-aware renderer exactly once — correct formatting, no duplication.
            visual.borrow_mut().end();
            render.feed(&buffered.borrow());
            result?
        }
        None => chat.turn(message, max_new, &mut |p| render.feed(p))?,
    };
    render.finish();
    // The reply is already on screen, so this cannot un-print it — it makes the reply's last line
    // an error instead of a rate, which is the difference between a user knowing the answer came
    // out of a mapping that moved and not knowing.
    watch.check()?;
    let rate = |n: usize, s: f64| if s > 0.0 { n as f64 / s } else { 0.0 };
    // print-ok: program OUTPUT — `infr run`'s always-on per-turn result line, the same category
    // as `infr bench`'s numbers.
    eprintln!(
        "[prefill {} tok @ {:.0} tok/s ({:.0} ms) | decode {} tok @ {:.1} tok/s]",
        stats.n_prompt,
        rate(stats.n_prompt, stats.prompt_secs),
        stats.prompt_secs * 1000.0,
        stats.n_gen,
        rate(stats.n_gen, stats.decode_secs),
    );
    Ok(())
}

/// Fixed-size scratch region (rows) the live view redraws in place — capped rather than sized to
/// the real terminal so there's no ioctl/terminal-size dependency: worst case on a narrower
/// terminal a long line wraps, which only affects this scratch region's own redraw math, never the
/// surrounding transcript.
const DG_VISUAL_ROWS: usize = 16;
/// Default/fallback column cap per rendered line (item-truncated — see [`DiffusionVisual::cols`]),
/// same conservative-width rationale as [`DG_VISUAL_ROWS`]. A parseable `$COLUMNS` narrower than
/// this clamps `cols` down further (audit finding 2: without that clamp, a narrower real terminal
/// WRAPS a `DG_VISUAL_COLS`-wide line, so the region occupies more than `DG_VISUAL_ROWS` actual
/// terminal rows and the fixed cursor-up math in `step`/`end` desyncs — frames smear into each
/// other instead of overwriting cleanly).
const DG_VISUAL_COLS: usize = 120;

/// `INFR_DIFFUSION_VISUAL` live denoise canvas view for `infr run` (diffusion-gemma only — see
/// `docs/models/diffusion-gemma.md`, ports the UX idea of the oracle's `--diffusion-visual` without
/// depending on it): per step, decode the block's CURRENT canvas fresh with a throwaway tokenizer
/// ([`infr_llama::chat::OaiRenderer::decode_ids`] — cheap, ≤ canvas_len tokens, no GPU work), render accepted
/// (committed) runs as normal text and not-yet-accepted (still renoising — this sampler has no
/// literal mask token, see `crate::diffusion`'s module doc) runs as a dim `·` placeholder, and
/// redraw a fixed-height region in place (cursor-up + erase, DEC synchronized-update framing) so
/// the terminal never scrolls mid-block.
///
/// The region is reserved LAZILY (the first `step` call after construction, or after the previous
/// region was erased by `end`) and erased every time a block finishes (`run_chat_turn`'s
/// `on_piece`, once per block now — see `DiffusionGemmaChat::generate_impl`'s doc) so that block's
/// permanent transcript text prints cleanly, scrolling up naturally; the NEXT block's first `step`
/// then reserves a fresh region below it. So at any moment at most one region is on screen, and it
/// only ever shows the block currently denoising.
struct DiffusionVisual {
    oai: infr_llama::chat::OaiRenderer,
    /// Rows the previous frame's redraw advanced past the region's top — 0 before the first frame
    /// (mirrors the oracle's `cb_data.vis_prev_rows`).
    prev_rows: usize,
    /// Whether a region is currently reserved on screen. `step` reserves one lazily when this is
    /// `false`; `end` erases the region and clears this back to `false` (a no-op if already
    /// clear — `run_chat_turn` calls `end` unconditionally on every `on_piece` and once more as a
    /// post-turn safety net).
    active: bool,
    /// Column cap for one rendered line, in DISPLAY ITEMS (audit finding 1: never raw chars/bytes
    /// of a pre-rendered ANSI string) — `min(DG_VISUAL_COLS, $COLUMNS - 1)` when `COLUMNS` parses
    /// to something usable, else `DG_VISUAL_COLS`. Best-effort: infr has no ioctl-based terminal
    /// size probe, and `$COLUMNS` is a shell-maintained convention, not guaranteed exported to a
    /// child process — this only ever narrows the conservative default, never widens past it.
    cols: usize,
}

impl DiffusionVisual {
    /// `None` unless `mode` is `"1"` (stdout must be a tty) or `"force"` (bypasses the tty check —
    /// for scripted verification against piped stdout, e.g. `... | tail -20`).
    ///
    /// `mode` is `infr run --diffusion-visual`'s value. This is a CLI PRESENTATION knob, not a
    /// `Config` field: nothing below `main` can observe it, and it steers a terminal
    /// drawing routine rather than the forward. The `INFR_DIFFUSION_VISUAL` spelling survives as
    /// clap's `env` fallback for the flag, so scripts that set it keep working (R2) and the value
    /// still enters through the flag layer, not a `std::env::var` in the middle of `cmd_run`.
    fn new(gguf: &Path, mode: &str, cfg: &Arc<Config>) -> anyhow::Result<Option<Self>> {
        let force = mode == "force";
        if !force && mode != "1" {
            return Ok(None);
        }
        if !force && !std::io::stdout().is_terminal() {
            return Ok(None);
        }
        let cols = std::env::var("COLUMNS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .and_then(|c| c.checked_sub(1))
            .filter(|&c| c > 0)
            .map_or(DG_VISUAL_COLS, |c| DG_VISUAL_COLS.min(c));
        Ok(Some(Self {
            oai: infr_llama::chat::OaiRenderer::open(gguf, cfg.clone())?,
            prev_rows: 0,
            active: false,
            cols,
        }))
    }

    /// Reserve the region: hide the cursor, print `DG_VISUAL_ROWS` blank lines (scrolls once if
    /// already at the bottom, exactly like a normal print would — scrollback stays intact), then
    /// park the cursor back at the region's top.
    fn begin(&mut self) {
        self.prev_rows = 0;
        // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
        // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        print!("\x1b[?25l{}", "\n".repeat(DG_VISUAL_ROWS));
        // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
        // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        print!("\x1b[{DG_VISUAL_ROWS}A");
        std::io::stdout().flush().ok();
        self.active = true;
    }

    /// Redraw the region for one denoise step — lazily reserving it first (`begin`) if the last
    /// finished block's `on_piece` erased it (or this is the turn's very first step).
    fn step(&mut self, view: infr_llama::diffusion::StepView) {
        use std::fmt::Write as _;
        if !self.active {
            self.begin();
        }
        // One flat (display_char, is_dim) sequence: accepted runs decode to real text, sanitized
        // per audit finding 3 (`\r` dropped — never jumps the cursor mid-line; `\t` -> a single
        // space, never a literal tab); not-yet-accepted runs render as a dim `·` placeholder.
        // Kept as tagged chars, NOT pre-rendered ANSI text, so the truncation/line-splitting below
        // always operates on DISPLAY items and never raw escape bytes (audit finding 1).
        let mut items: Vec<(char, bool)> = Vec::new();
        let mut i = 0;
        while i < view.canvas.len() {
            if view.accepted[i] {
                let start = i;
                while i < view.canvas.len() && view.accepted[i] {
                    i += 1;
                }
                if let Ok(s) = self.oai.decode_ids(&view.canvas[start..i]) {
                    for c in s.chars() {
                        match c {
                            '\r' => {}                        // dropped: never jump the cursor
                            '\t' => items.push((' ', false)), // one space, never a literal tab
                            _ => items.push((c, false)),
                        }
                    }
                }
            } else {
                let start = i;
                while i < view.canvas.len() && !view.accepted[i] {
                    i += 1;
                }
                for _ in start..i {
                    items.push(('·', true));
                }
            }
        }

        // Split into display lines on '\n' only (audit finding 3's other half — a literal '\n' in
        // decoded text is the sole line-break signal), each capped at `self.cols` ITEMS (audit
        // findings 1/2), then rendered with dim runs balanced one `\x1b[2m`/`\x1b[0m` pair at a
        // time (`render_dim_line`) — never a bare escape fragment, never a leaked dim mode.
        let mut lines: Vec<Vec<(char, bool)>> = vec![Vec::new()];
        for &(c, dim) in &items {
            if c == '\n' {
                lines.push(Vec::new());
            } else {
                lines
                    .last_mut()
                    .expect("`lines` starts with one line and only grows")
                    .push((c, dim));
            }
        }
        // No header line (user feedback: the "[diffusion] block N step S/M" rows read as
        // noise) — the resolving canvas itself is the progress indicator.
        let _ = (view.block, view.step, view.max_steps, view.committed_before);
        let mut rows: Vec<String> = Vec::new();
        for line in &lines {
            let cut = line.len().min(self.cols);
            rows.push(render_dim_line(&line[..cut]));
        }
        let keep = rows.len().min(DG_VISUAL_ROWS);
        let shown = &rows[rows.len() - keep..];

        // ?7l: auto-wrap OFF for the frame — a too-long line truncates at the margin instead
        // of wrapping to a second physical row, which would desync the fixed-row cursor math
        // (COLUMNS is a shell variable most shells don't export, so the item clamp can't know
        // the real width). Restored (?7h) at frame end.
        let mut frame = String::from("\x1b[?2026h\x1b[?7l"); // begin synchronized update
        if self.prev_rows > 0 {
            // Writing to a String cannot fail.
            let _ = write!(frame, "\x1b[{}A", self.prev_rows);
        }
        frame.push('\r');
        for r in 0..DG_VISUAL_ROWS {
            if let Some(line) = shown.get(r) {
                frame.push_str(line);
            }
            frame.push_str("\x1b[K"); // erase to end of line — clears a shorter previous frame
            if r + 1 < DG_VISUAL_ROWS {
                frame.push('\n');
            }
        }
        frame.push_str("\x1b[?7h\x1b[?2026l"); // auto-wrap back on, end synchronized update
        self.prev_rows = DG_VISUAL_ROWS - 1;
        // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
        // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        print!("{frame}");
        std::io::stdout().flush().ok();
    }

    /// Erase the region and restore the cursor, if one is currently reserved (a no-op otherwise —
    /// safe to call unconditionally, e.g. after every finished block AND once more at turn end).
    fn end(&mut self) {
        use std::fmt::Write as _;
        if !self.active {
            return;
        }
        let mut frame = String::new();
        if self.prev_rows > 0 {
            // Writing to a String cannot fail.
            let _ = write!(frame, "\x1b[{}A", self.prev_rows);
        }
        frame.push_str("\r\x1b[J\x1b[?25h"); // erase from cursor to end of screen, show cursor
                                             // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                                             // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        print!("{frame}");
        std::io::stdout().flush().ok();
        self.prev_rows = 0;
        self.active = false;
    }
}

/// Render one line's `(display_char, is_dim)` items, wrapping each maximal DIM RUN in exactly one
/// `\x1b[2m`/`\x1b[0m` pair — the fix for audit finding 1: the old code truncated a pre-rendered
/// `"\x1b[2m·\x1b[0m"` string by raw `char` count, which could cut an escape sequence in half
/// (printing a literal `[2m` fragment) and/or drop the trailing reset, leaking dim mode into
/// whatever printed next. Operating on tagged items instead of ANSI bytes makes that class of bug
/// unrepresentable: every emitted `\x1b[2m` here is always paired with an `\x1b[0m` on the same
/// line, and truncation (by the caller, before this runs) only ever drops whole items.
fn render_dim_line(items: &[(char, bool)]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < items.len() {
        if items[i].1 {
            out.push_str("\x1b[2m");
            while i < items.len() && items[i].1 {
                out.push(items[i].0);
                i += 1;
            }
            out.push_str("\x1b[0m");
        } else {
            while i < items.len() && !items[i].1 {
                out.push(items[i].0);
                i += 1;
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
