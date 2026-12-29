//! `infr run`: one reply, or the REPL.

use crate::*;

mod diffusion_visual;

use diffusion_visual::DiffusionVisual;

/// Streams generated text through THE shared reasoning splitter (`infr_chat::ChatStream` — the
/// same one `infr serve` emits OpenAI deltas from), dimming the reasoning so it's visually
/// distinct from the answer. Because run and serve consume one splitter, every thinking model is
/// exposed identically on both surfaces — a new reasoning format lands in `infr-chat` once. On a
/// non-TTY the model's text passes through to `piped` (textual markers kept; the control-token
/// marker characters of [`infr_chat::Marker`] left out).
struct ThinkRender<W = std::io::Stdout> {
    split: infr_chat::ChatStream,
    in_think: bool,
    tty: bool,
    piped: W,
}
impl ThinkRender {
    /// `thinking` is whether thinking is on for the turn, as its prompt was rendered
    /// ([`infr_chat::thinking_enabled`]); `format` is how the model writes its calls.
    fn new(thinking: bool, format: infr_chat::OutputFormat) -> Self {
        use std::io::IsTerminal;
        Self {
            split: infr_chat::ChatStream::new(None, thinking, format),
            in_think: false,
            tty: std::io::stdout().is_terminal(),
            piped: std::io::stdout(),
        }
    }
}
impl<W: std::io::Write> ThinkRender<W> {
    fn feed(&mut self, delta: &str) {
        use std::io::Write;
        if !self.tty && self.split.is_harmony() {
            let (piped, in_think) = (&mut self.piped, &mut self.in_think);
            self.split
                .push(delta, &mut |d| Self::render_piped(d, piped, in_think));
            let _ = self.piped.flush();
            return;
        }
        if !self.tty {
            // Program output, as `print!` writes it, a failure included.
            write!(self.piped, "{}", infr_chat::strip_markers(delta))
                .expect("failed printing to stdout");
            let _ = self.piped.flush();
            return;
        }
        let in_think = &mut self.in_think;
        self.split.push(delta, &mut |d| Self::render(d, in_think));
        let _ = std::io::stdout().flush();
    }
    /// A harmony reply to a pipe: its text without the headers, a blank line between the
    /// reasoning and the answer.
    fn render_piped(d: infr_chat::Delta, piped: &mut W, in_think: &mut bool) {
        let text = match d {
            infr_chat::Delta::Reasoning(t) => {
                *in_think = true;
                t
            }
            infr_chat::Delta::Content(t) => {
                if std::mem::take(in_think) {
                    format!("\n\n{t}")
                } else {
                    t
                }
            }
            infr_chat::Delta::ToolCall { .. }
            | infr_chat::Delta::CustomToolCall { .. }
            | infr_chat::Delta::Logprob(_) => return,
        };
        // Program output, as `print!` writes it, a failure included.
        write!(piped, "{text}").expect("failed printing to stdout");
    }
    fn finish(&mut self) {
        use std::io::Write;
        if !self.tty && self.split.is_harmony() {
            let (piped, in_think) = (&mut self.piped, &mut self.in_think);
            self.split
                .finish(&mut |d| Self::render_piped(d, piped, in_think));
        }
        if self.tty {
            let in_think = &mut self.in_think;
            self.split.finish(&mut |d| Self::render(d, in_think));
            if *in_think {
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and
                // takes no lock (see `infr_plat::signal::install_handlers`); `tracing` allocates
                // and locks.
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
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw
                    // and takes no lock (see `infr_plat::signal::install_handlers`); `tracing`
                    // allocates and locks.
                    print!("[2;3m");
                    *in_think = true;
                }
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and
                // takes no lock (see `infr_plat::signal::install_handlers`); `tracing` allocates
                // and locks.
                print!("{t}");
            }
            infr_chat::Delta::Content(t) => {
                if *in_think {
                    // Close the dim reasoning with a blank line: `<think>` models emit their own
                    // whitespace around `</think>`, but channel-format models (diffusion-gemma,
                    // E2B) end reasoning at a bare `<channel|>` — without this the answer renders
                    // GLUED to the last thinking line ("…clearly.The capital of France is Paris.").
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw
                    // and takes no lock (see `infr_plat::signal::install_handlers`); `tracing`
                    // allocates and locks.
                    print!("[0m\n\n");
                    *in_think = false;
                    // The splitter strips markers, not whitespace: a think-model's own newline
                    // after `</think>` shouldn't stack a third blank line on top of ours.
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw
                    // and takes no lock (see `infr_plat::signal::install_handlers`); `tracing`
                    // allocates and locks.
                    print!("{}", t.trim_start_matches('\n'));
                    return;
                }
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and
                // takes no lock (see `infr_plat::signal::install_handlers`); `tracing` allocates
                // and locks.
                print!("{t}");
            }
            infr_chat::Delta::ToolCall { .. } | infr_chat::Delta::CustomToolCall { .. } => {}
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
    // Fail fast on a missing/unreadable/malformed template file or invalid spec combination before
    // downloading or loading weights.
    crate::chat_model::validate_spec_cfg(cfg)?;
    cfg.rope.yarn_opt_in().map_err(anyhow::Error::msg)?;
    if let Some(path) = cfg.chat.template_file.as_deref() {
        infr_chat::load_template_file(path)?;
    }
    let (gguf, tok) = resolve(model, cfg)?;
    // Stamped next to the mapping it guards; every generation below, one-shot or a chat turn, is
    // checked before and after.
    let watch = infr_llama::WeightWatch::open_model(&gguf)?;
    // diffusion-gemma (block text-diffusion, docs/models/diffusion-gemma.md): a cheap arch peek (no
    // full SeamModel load) so the default token budget below and the ChatModel selection further
    // down can both branch on it. -n/max_new drives `blocks = ceil(n_predict / canvas_length)`
    // (256-token canvas) rather than autoregressive tokens, so the AR default of 2048 would run 8
    // whole blocks for a "Hi" reply; 1024 (4 blocks) is the same order of magnitude as a normal
    // chat reply and still overridable via INFR_MAX_NEW.
    let is_dg = infr_llama::diffusion::is_diffusion_gemma(&gguf)?;
    let is_text_diff = infr_llama::diffusion::is_text_diffusion(&gguf)?;
    // Generation ceiling per reply (a turn also caps to remaining context). High enough for long
    // answers (lists/stories); override with `--max-new` / `sampling.max_new` / INFR_MAX_NEW.
    //
    // The knob has TWO defaults on this path — 2048 autoregressive, 1024 for diffusion-gemma — and
    // `SamplingCfg::default()` can only carry one, so the fallback stays HERE and `specified`
    // decides which side to take. That is exactly what the transitional env bridge used to encode
    // by publishing `INFR_MAX_NEW` only when a layer had named it.
    let max_new = if specified.is_path_set("sampling.max_new") {
        cfg.sampling.max_new
    } else if is_dg {
        1024
    } else if is_text_diff {
        256
    } else {
        2048
    };

    // The multi-GPU modes run one-shot. Unset ⇒ the normal persistent-session chat below.
    //
    // PIPELINE (layer split), `INFR_PIPELINE=Vulkan0,Vulkan1`: ONE model's layers are split across
    // the listed devices (weights + KV per layer resident on their device, the residual handed
    // across the boundary). Dense models only: a capacity path (run a model too big for one
    // device), byte-identical to single-device.
    //
    // TENSOR PARALLELISM, `INFR_TENSOR_PARALLEL`: each layer's weight matrices are SHARDED across
    // the devices (column-parallel q/k/v/gate/up, row-parallel o/down) with a P2P all-reduce per
    // attention + per FFN, which splits the single-stream decode's weight GEMV. Dense models only;
    // output equals single-device to reduction-order tolerance.
    //
    // EXPERT PARALLELISM (MoE), `INFR_EXPERT_PARALLEL`: the model's experts are SPLIT across the
    // devices (rank r owns experts [r·E/W, (r+1)·E/W)); the router + attention run replicated on
    // every rank, each computes only its band's experts, and one P2P all-reduce per MoE layer
    // combines the partial expert outputs. MoE models only; output equals single-device to
    // reduction-order tolerance.
    #[cfg(target_os = "macos")]
    if cfg.multi.pipeline.is_some()
        || cfg.multi.tensor_parallel.is_some()
        || cfg.multi.expert_parallel.is_some()
    {
        return Err(vulkan_unavailable());
    }
    #[cfg(not(target_os = "macos"))]
    {
        type OneShot = anyhow::Result<(String, infr_llama::GenStats)>;
        type Generate = fn(&infr_llama::SeamModel, &[usize], &str, usize) -> OneShot;
        let multi_gpu: Option<(&str, &str, &[usize], Generate)> =
            if let Some(devices) = infr_llama::seam::pipeline_devices(cfg) {
                Some((
                    "INFR_PIPELINE",
                    "dense",
                    devices,
                    infr_llama::SeamModel::generate_dense_vulkan_pipeline,
                ))
            } else if let Some(devices) = infr_llama::seam::tensor_parallel_devices(cfg) {
                Some((
                    "INFR_TENSOR_PARALLEL",
                    "dense",
                    devices,
                    infr_llama::SeamModel::generate_dense_vulkan_tp,
                ))
            } else if let Some(devices) = infr_llama::seam::expert_parallel_devices(cfg) {
                Some((
                    "INFR_EXPERT_PARALLEL",
                    "MoE",
                    devices,
                    infr_llama::SeamModel::generate_moe_vulkan_ep,
                ))
            } else {
                None
            };
        if let Some((var, kind, devices, generate)) = multi_gpu {
            let Some(msg) = message else {
                anyhow::bail!(
                    "{var} runs one-shot: pass a message, e.g. \
                     {var}=Vulkan0,Vulkan1 infr run {model} \"your prompt\""
                );
            };
            if is_dg || is_text_diff || !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
                anyhow::bail!(
                    "{var} is a Vulkan {kind} path — not compatible with INFR_DEV=cpu / INFR_DEV=metal / diffusion"
                );
            }
            let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
            let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg)?;
            let rendered = loaded.render_chat(msg)?;
            let (out, stats) =
                checked_one_shot(&watch, || generate(&loaded, devices, &rendered, max_new))?;
            // print-ok: program OUTPUT — the one-shot generated text, the point of the command.
            println!("{out}");
            warn_if_cut(&stats);
            return Ok(());
        }
    }

    // Build the per-backend generation primitive (`ChatModel`) — the ONE `build_chat_model` funnel
    // shared with `cmd_serve` (DG→Metal→CPU→Vulkan by the env-selected backend) — then wrap it in
    // the ONE shared `Chat` (infr_llama::model) that owns history + `<think>`-stripping and drives
    // the single REPL below. Every backend does history-based multi-turn; qwen35 (Qwen3.5) rides
    // the SAME standard `ChatModel` structs (issue #30). Model-aware chat sampling first
    // (arch-family table, generation_config sibling, then the GGUF's `general.sampling.*` keys; a
    // user `--temp`/`--top-k`/`--top-p` already in the env wins).
    let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
    let mut model = build_chat_model(&gguf, tok.as_deref(), is_dg, &cfg)?;
    // Compile the lazily-built pipelines NOW (like `serve` does before its first request) so the
    // first turn's reported prefill rate measures prefill, not one-time pipeline builds — a cold
    // diffusion-gemma prefill measured 26 t/s vs 1424 t/s warm, all compile.
    model.warmup()?;
    let mut chat = infr_llama::chat::Chat::new(
        model,
        infr_chat::thinking_enabled(&cfg),
        infr_llama::chat::output_format_of(&gguf, tok.as_deref(), &cfg)?,
    );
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
            // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and
            // takes no lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and
            // locks.
            Some(s) => print!("\n[{s}] > "),
            // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and
            // takes no lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and
            // locks.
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
        // A shutdown-aborted turn reports the abort as an error; don't print it as a failure,
        // just leave the REPL (main then exits 130/143).
        if let Err(e) = run_chat_turn(
            &mut chat,
            line,
            max_new,
            visual.as_mut(),
            &watch,
            infr_chat::thinking_enabled(&cfg),
        ) && !infr_core::shutdown::shutdown_requested()
        {
            // print-ok: the REPL's reply to a failed turn, not a diagnostic about the process —
            // kept unprefixed so it reads like a shell reporting a failed command.
            eprintln!("{}", failed_turn_line(&e));
        }
        if infr_core::shutdown::shutdown_requested() {
            break;
        }
    }
    Ok(())
}

/// What the REPL prints for a turn that failed: the whole chain of causes.
fn failed_turn_line(e: &anyhow::Error) -> String {
    format!("error: {e:#}")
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

/// Run one chat turn through the shared [`infr_llama::chat::Chat`]: stream pieces via the `<think>`
/// renderer, then print the prefill/decode stats line. `visual: Some` (diffusion-gemma,
/// `INFR_DIFFUSION_VISUAL` set, stdout a tty) drives the turn through `turn_with_step_hook`
/// instead, so the live canvas view redraws in a reserved terminal region while a block denoises;
/// `None` is the exact pre-existing `chat.turn` call, byte-for-byte.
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
    let mut render = ThinkRender::new(thinking, chat.output_format());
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
    warn_if_cut(&stats);
    Ok(())
}

/// Say on stderr that the context, and not `--max-new`, ended a reply.
fn warn_if_cut(stats: &infr_llama::GenStats) {
    if stats.ctx_full {
        tracing::warn!(
            "the context cut the reply after {} tokens; --ctx sets a larger one",
            stats.n_gen
        );
    }
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
