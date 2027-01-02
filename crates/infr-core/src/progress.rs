//! Shared progress-bar style (thin wrapper over `indicatif`) so every long operation — model
//! downloads, weight loading, … — looks identical. Use [`bar`] wherever you need progress.
//!
//! Every display lives on one [`Screen`], so [`hand_over_terminal`] can keep all of them off the
//! terminal while a child process owns it.
//!
//! Nothing here, and no caller, may use `indicatif`'s `suspend` (on a group or a bar): it unwraps
//! its terminal writes under the group's lock, so one failed write panics and poisons every later
//! display. Use [`status_line`] or [`above_bars`].
//!
//! Layout is a single auto-width line: details on the left/right, the bar fills the middle:
//! ```text
//! label   92% [█████████████████████████▓░░] 37/40 layers (3s)
//! label   50% [█████████████▓░░░░░░░░░░░░░░] 4.2 GiB/8.4 GiB (180 MiB/s, ETA 23s)
//! ```

use indicatif::{
    MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle, TermLike, WeakProgressBar,
};
use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::Duration;

/// High-contrast bar characters: filled (`█`), active head (`▓`), empty (`░`).
pub const BAR_PROGRESS_CHARS: &str = "█▓░";

/// Template for byte-transfer progress bars (`Downloading`, `Verifying`, `loading weights`).
pub const BYTES_TEMPLATE: &str = "{msg}  {percent:>3}% [{wide_bar:.cyan/dim}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})";

/// Template for discrete-item progress bars (`layers`, etc.).
pub const ITEMS_TEMPLATE_PREFIX: &str = "{msg}  {percent:>3}% [{wide_bar:.cyan/dim}] ";

/// Template for non-byte finalizing/indeterminate status spinners.
pub const SPINNER_TEMPLATE: &str = "{msg}  {spinner:.green} {elapsed}";

/// What the bar counts — controls the left/right stat fields (the layout is identical either way).
pub enum Unit {
    /// Byte transfer: `done/total … rate ETA` (e.g. downloads).
    Bytes,
    /// A count of discrete items named by the string (e.g. `Items("layers")`).
    Items(&'static str),
}

/// Format `bytes` in human-readable IEC units (`B`, `KiB`, `MiB`, `GiB`, `TiB`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MIB {
        format!("{:.1} KiB", b / KIB)
    } else if b < GIB {
        format!("{:.1} MiB", b / MIB)
    } else if b < TIB {
        format!("{:.2} GiB", b / GIB)
    } else {
        format!("{:.2} TiB", b / TIB)
    }
}

/// Where the displays draw while the terminal is handed over. Not a hidden draw target: a bar
/// drawing on one of those keeps its last line, and would show it again after the hand-over, even
/// one that has finished since.
#[derive(Debug)]
struct Discard;

impl TermLike for Discard {
    fn width(&self) -> u16 {
        80
    }
    fn move_cursor_up(&self, _n: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_down(&self, _n: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_right(&self, _n: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_left(&self, _n: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn write_line(&self, _s: &str) -> std::io::Result<()> {
        Ok(())
    }
    fn write_str(&self, _s: &str) -> std::io::Result<()> {
        Ok(())
    }
    fn clear_line(&self) -> std::io::Result<()> {
        Ok(())
    }
    fn flush(&self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The terminal the process's progress displays share, and the gate that hides them while it is
/// handed to a child process. The process has one ([`screen`]); a test makes its own.
#[derive(Clone)]
pub struct Screen(Arc<ScreenState>);

struct ScreenState {
    /// Every bar is a member, so swapping this one target takes them all off the terminal, bars
    /// already alive too.
    bars: MultiProgress,
    /// The draw target to go back to once the last [`Handover`] is gone.
    shown: Box<dyn Fn() -> ProgressDrawTarget + Send + Sync>,
    /// Live [`Handover`]s.
    handovers: AtomicUsize,
    /// Keeps the count and the draw target in step across threads. Readers of the count never
    /// take it, so they can run under `indicatif`'s own lock.
    switch: Mutex<()>,
    /// The bars added to the group that somebody still holds; `indicatif` does not say whether
    /// any is drawn.
    added: Mutex<Vec<WeakProgressBar>>,
}

impl Screen {
    /// A screen drawing on what `shown` returns.
    pub fn new(shown: impl Fn() -> ProgressDrawTarget + Send + Sync + 'static) -> Self {
        Self(Arc::new(ScreenState {
            bars: MultiProgress::with_draw_target(shown()),
            shown: Box::new(shown),
            handovers: AtomicUsize::new(0),
            switch: Mutex::new(()),
            added: Mutex::new(Vec::new()),
        }))
    }

    /// A screen that never draws.
    pub fn hidden() -> Self {
        Self::new(ProgressDrawTarget::hidden)
    }

    /// Clear the displays and keep them off the terminal until the guard is dropped. Guards
    /// nest, and may be dropped in any order.
    pub fn hand_over(&self) -> Handover {
        let _switch = self.0.switch.lock().unwrap_or_else(PoisonError::into_inner);
        if self.0.handovers.fetch_add(1, Ordering::AcqRel) == 0 {
            // A terminal that cannot be cleared is not a reason to leave the bars drawing on it.
            let _ = self.0.bars.clear();
            self.0
                .bars
                .set_draw_target(ProgressDrawTarget::term_like(Box::new(Discard)));
        }
        Handover(self.clone())
    }

    /// Whether a [`Handover`] is alive.
    pub fn is_handed_over(&self) -> bool {
        self.0.handovers.load(Ordering::Acquire) > 0
    }

    /// [`bar`] on this screen.
    fn bar(&self, total: Option<u64>, label: &str, unit: Unit) -> ProgressBar {
        self.track(self.0.bars.add(styled_hidden(total, label, unit)))
    }

    /// Note that `pb` is in a group on this screen.
    fn track(&self, pb: ProgressBar) -> ProgressBar {
        let mut added = self.0.added.lock().unwrap_or_else(PoisonError::into_inner);
        added.retain(|bar| bar.upgrade().is_some());
        added.push(pb.downgrade());
        pb
    }

    /// Whether a bar is held that has not finished, so that a line is drawn below a status line.
    fn has_live_bar(&self) -> bool {
        let added = self.0.added.lock().unwrap_or_else(PoisonError::into_inner);
        added
            .iter()
            .filter_map(WeakProgressBar::upgrade)
            .any(|bar| !bar.is_finished())
    }

    /// [`status_line`] into `out`.
    fn write_status(&self, group: &MultiProgress, msg: &str, out: &mut dyn Write) {
        if self.is_handed_over() {
            return;
        }
        // `println` draws nothing on a hidden group, so a piped run gets the line from `out`. It
        // also ends no line, leaving that to a bar below: with none, `out` gets this one too.
        // Nothing can act on a status line that cannot be written.
        if group.is_hidden() || !self.has_live_bar() {
            let _ = writeln!(out, "{msg}");
        } else {
            let _ = group.println(msg);
        }
    }
}

/// The terminal is handed over while this is alive (see [`Screen::hand_over`]).
#[must_use = "the displays come back when this is dropped"]
pub struct Handover(Screen);

impl Drop for Handover {
    fn drop(&mut self) {
        let state = &self.0.0;
        let _switch = state.switch.lock().unwrap_or_else(PoisonError::into_inner);
        if state.handovers.fetch_sub(1, Ordering::AcqRel) == 1 {
            state.bars.set_draw_target((state.shown)());
        }
    }
}

/// The process's screen: stderr, hidden when that isn't a TTY (piped output, `infr serve`) so the
/// bars never spam logs.
pub fn screen() -> &'static Screen {
    static SCREEN: LazyLock<Screen> = LazyLock::new(|| {
        Screen::new(|| {
            if std::io::stderr().is_terminal() {
                ProgressDrawTarget::stderr()
            } else {
                ProgressDrawTarget::hidden()
            }
        })
    });
    &SCREEN
}

/// Keep every progress display off the terminal until the guard is dropped, for a child process
/// that draws on it.
pub fn hand_over_terminal() -> Handover {
    screen().hand_over()
}

/// A consistently-styled, auto-width progress bar.
///
/// - `total: Some(n)` → a full-width bar; `None` → a spinner (unknown length).
/// - `label` is the left-most field (the `{msg}`).
/// - Draws on [`screen`], so it is hidden off a TTY and while the terminal is handed over.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn bar(total: Option<u64>, label: &str, unit: Unit) -> ProgressBar {
    screen().bar(total, label, unit)
}

/// Build the styled bar on a hidden draw target so neither `set_style` nor setting the initial
/// message emits a `0 B/...` line straight to stderr before [`bar_in`] hands the bar to a
/// [`MultiProgress`].
fn styled_hidden(total: Option<u64>, label: &str, unit: Unit) -> ProgressBar {
    match total {
        Some(n) => {
            let template = match unit {
                Unit::Bytes => BYTES_TEMPLATE.to_string(),
                Unit::Items(name) => {
                    format!("{ITEMS_TEMPLATE_PREFIX}{{pos}}/{{len}} {name} ({{elapsed}})")
                }
            };
            ProgressBar::with_draw_target(Some(n), ProgressDrawTarget::hidden())
                .with_style(
                    ProgressStyle::with_template(&template)
                        .expect("the bar template is built from constants")
                        .progress_chars(BAR_PROGRESS_CHARS),
                )
                .with_message(label.to_owned())
        }
        None => {
            let template = match unit {
                Unit::Bytes => {
                    "{msg}  {spinner:.green} {bytes} ({bytes_per_sec}, {elapsed})".to_string()
                }
                Unit::Items("") => SPINNER_TEMPLATE.to_string(),
                Unit::Items(name) => {
                    format!("{{msg}}  {{spinner:.green}} {{pos}}/{{len}} {name} ({{elapsed}})")
                }
            };
            ProgressBar::with_draw_target(None, ProgressDrawTarget::hidden())
                .with_style(
                    ProgressStyle::with_template(&template)
                        .expect("the spinner template is built from constants"),
                )
                .with_message(label.to_owned())
        }
    }
}

/// Clear a bar [`bar`] made and take it off the screen's group. A finished bar left in the group is
/// not freed while one above it draws nothing (hidden off a TTY), so they would pile up.
pub fn retire(pb: &ProgressBar) {
    pb.finish_and_clear();
    screen().0.bars.remove(pb);
}

/// A set of bars that share the terminal, one line each.
///
/// Needed as soon as two things make progress at the same time — `infr pull` fetching several
/// shards of a split model concurrently. Bars that address the terminal on their own all draw on
/// its last line and overwrite each other; a group gives each of its bars a line and redraws them
/// together.
///
/// This is [`screen`]'s group, the one [`bar`] draws in too, so it is hidden exactly when `bar`
/// is — and the hiding propagates to every bar added with [`bar_in`], because
/// `MultiProgress::add` REPLACES a bar's own draw target with the group's.
pub fn group() -> MultiProgress {
    screen().0.bars.clone()
}

/// A [`bar`] that draws as one line of `group`.
pub fn bar_in(group: &MultiProgress, total: Option<u64>, label: &str, unit: Unit) -> ProgressBar {
    screen().track(group.add(styled_hidden(total, label, unit)))
}

/// An indeterminate status spinner inside `group`, ticking automatically while visible. Call
/// `ProgressBar::disable_steady_tick` before finishing or abandoning it.
pub fn spinner_in(group: &MultiProgress, label: &str) -> ProgressBar {
    let pb = screen().track(group.add(styled_hidden(None, label, Unit::Items(""))));
    if !pb.is_hidden() {
        pb.enable_steady_tick(Duration::from_millis(80));
    }
    pb
}

/// Print one clean human-facing status line on its own row, above any active bars in `group`:
/// through the group where it draws a bar, else to stderr. Dropped while the terminal is handed
/// over.
pub fn status_line(group: &MultiProgress, msg: &str) {
    screen().write_status(group, msg, &mut std::io::stderr());
}

/// Run `write`, which prints to stderr by its own means (a `tracing` event), with `group`'s bars
/// cleared off the terminal. Each bar comes back at its next update. The bars are not held off
/// meanwhile: one that updates while `write` runs can share its line, and with two or more the
/// redraw after that can erase it.
pub fn above_bars(group: &MultiProgress, write: impl FnOnce()) {
    // A terminal that cannot be cleared is not a reason to lose what is to be written.
    let _ = group.clear();
    write();
}

/// Shorten `label` in the middle with `…` when it exceeds `max_chars` so transient progress bars
/// keep room for the bar itself even on narrower terminals while preserving both the start and the
/// trailing shard/extension suffix.
pub fn compact_label(label: &str, max_chars: usize) -> String {
    let count = label.chars().count();
    if count <= max_chars || max_chars < 5 {
        return label.to_owned();
    }
    let keep = max_chars - 1;
    let head_len = keep / 2;
    let tail_len = keep - head_len;
    let head: String = label.chars().take(head_len).collect();
    let tail: String = label.chars().skip(count - tail_len).collect();
    format!("{head}…{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake terminal that keeps everything written to it, so a test can read what the bars drew.
    /// `cargo test` captures stderr and `Term::is_term()` is false there, which would make every
    /// real draw target hidden and every assertion below vacuous.
    #[derive(Debug, Default, Clone)]
    struct FakeTerm {
        written: std::sync::Arc<Mutex<String>>,
        cleared: std::sync::Arc<AtomicUsize>,
    }

    impl FakeTerm {
        fn text(&self) -> String {
            self.written.lock().unwrap().clone()
        }
    }

    impl TermLike for FakeTerm {
        fn width(&self) -> u16 {
            120
        }
        fn move_cursor_up(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_down(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_right(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_left(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn write_line(&self, s: &str) -> std::io::Result<()> {
            self.written.lock().unwrap().push_str(s);
            self.written.lock().unwrap().push('\n');
            Ok(())
        }
        fn write_str(&self, s: &str) -> std::io::Result<()> {
            self.written.lock().unwrap().push_str(s);
            Ok(())
        }
        fn clear_line(&self) -> std::io::Result<()> {
            self.cleared.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn flush(&self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Concurrent bars must each keep their own line rather than overwrite one another — the whole
    /// reason [`group`] exists. Both labels present in one draw is what "each got a line" looks
    /// like from out here.
    #[test]
    fn a_group_draws_every_member() {
        let term = FakeTerm::default();
        let g =
            MultiProgress::with_draw_target(ProgressDrawTarget::term_like(Box::new(term.clone())));
        let a = bar_in(&g, Some(10), "shard-one", Unit::Bytes);
        let b = bar_in(&g, Some(10), "shard-two", Unit::Bytes);
        a.inc(1);
        b.inc(1);
        let drawn = term.text();
        assert!(drawn.contains("shard-one"), "{drawn:?}");
        assert!(drawn.contains("shard-two"), "{drawn:?}");
    }

    /// The GROUP decides whether its bars draw. `MultiProgress::add` replaces a bar's own draw
    /// target, so off a TTY the hiding has to come from the group or `infr pull` sprays escape
    /// sequences into a piped log — and a bar that never joined the group would report hidden here
    /// for the wrong reason (stderr is captured under `cargo test`), which is what the visible half
    /// rules out.
    #[test]
    fn group_visibility_decides_its_bars() {
        let visible = MultiProgress::with_draw_target(ProgressDrawTarget::term_like(Box::new(
            FakeTerm::default(),
        )));
        assert!(!bar_in(&visible, Some(10), "x", Unit::Bytes).is_hidden());
        let hidden = MultiProgress::with_draw_target(ProgressDrawTarget::hidden());
        assert!(bar_in(&hidden, Some(10), "x", Unit::Bytes).is_hidden());
    }

    /// Creating a bar inside a group must not emit a `0 B/...` line before the group draws it
    /// (preventing a pre-group draw from getting glued onto the group's first redraw).
    #[test]
    fn bar_in_emits_no_output_before_first_update() {
        let term = FakeTerm::default();
        let g =
            MultiProgress::with_draw_target(ProgressDrawTarget::term_like(Box::new(term.clone())));
        let pb = bar_in(&g, Some(1_000), "model.gguf", Unit::Bytes);
        assert!(
            term.text().is_empty(),
            "bar_in must not draw before an update/tick: {:?}",
            term.text()
        );
        pb.finish_and_clear();
    }

    /// Byte bars render percentage (`%`) and high-contrast `█`/`░` symbols instead of `━`/`─`.
    #[test]
    fn bytes_bar_renders_percentage_and_high_contrast_symbols() {
        let term = FakeTerm::default();
        let g =
            MultiProgress::with_draw_target(ProgressDrawTarget::term_like(Box::new(term.clone())));
        let pb = bar_in(&g, Some(100), "model.gguf", Unit::Bytes);
        pb.set_position(63);
        pb.tick();
        let drawn = term.text();
        assert!(drawn.contains("model.gguf"), "{drawn:?}");
        assert!(drawn.contains(" 63%"), "{drawn:?}");
        assert!(drawn.contains('█'), "{drawn:?}");
        assert!(drawn.contains('░'), "{drawn:?}");
        assert!(!drawn.contains('━') && !drawn.contains('─'), "{drawn:?}");
        pb.finish_and_clear();
    }

    /// Spinners inside a group render their label and stop cleanly when disabled.
    #[test]
    fn spinner_in_renders_label_and_clears_cleanly() {
        let term = FakeTerm::default();
        let g =
            MultiProgress::with_draw_target(ProgressDrawTarget::term_like(Box::new(term.clone())));
        let sp = spinner_in(&g, "Finalizing model.gguf");
        sp.tick();
        sp.disable_steady_tick();
        sp.finish_and_clear();
        let drawn = term.text();
        assert!(drawn.contains("Finalizing model.gguf"), "{drawn:?}");
    }

    fn screen_on(term: &FakeTerm) -> Screen {
        let term = term.clone();
        Screen::new(move || ProgressDrawTarget::term_like(Box::new(term.clone())))
    }

    /// A handed-over terminal gets nothing, from a bar made before the hand-over or during it,
    /// and both draw again once the guard is dropped, as they stand by then.
    #[test]
    fn a_handed_over_terminal_gets_no_bar() {
        let term = FakeTerm::default();
        let screen = screen_on(&term);
        let older = screen.bar(Some(10), "older", Unit::Bytes);
        older.tick();
        assert!(term.text().contains("older"), "{:?}", term.text());
        let done = screen.bar(Some(10), "done-since", Unit::Bytes);
        done.tick();

        let held = screen.hand_over();
        let before = term.text();
        let newer = screen.bar(Some(10), "newer", Unit::Bytes);
        older.inc(5);
        older.tick();
        newer.inc(5);
        newer.tick();
        older.set_message("older, moved on");
        done.finish_and_clear();
        assert_eq!(term.text(), before);

        drop(held);
        newer.tick();
        let drawn = term.text();
        assert!(drawn[before.len()..].contains("newer"), "{drawn:?}");
        assert!(
            drawn[before.len()..].contains("older, moved on"),
            "{drawn:?}"
        );
        assert!(!drawn[before.len()..].contains("done-since"), "{drawn:?}");
    }

    /// What is on the terminal when it is handed over is cleared off it.
    #[test]
    fn handing_over_clears_a_live_bar() {
        let term = FakeTerm::default();
        let screen = screen_on(&term);
        let pb = screen.bar(Some(10), "live", Unit::Bytes);
        pb.tick();
        let before = term.cleared.load(Ordering::SeqCst);
        let _held = screen.hand_over();
        assert!(term.cleared.load(Ordering::SeqCst) > before);
    }

    /// Serializes the tests that use the process's [`screen`], so parallel `cargo test` threads do
    /// not swap its target or hand it over under one another.
    static PROCESS_SCREEN_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// The bars the rest of the process makes, through [`bar`] and through [`group`], are the
    /// process screen's and obey its hand-over. The screen's target is swapped for a fake
    /// terminal, so this does not depend on the test runner's stderr.
    #[test]
    fn the_process_bars_obey_the_process_hand_over() {
        let _lock = PROCESS_SCREEN_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let term = FakeTerm::default();
        screen()
            .0
            .bars
            .set_draw_target(ProgressDrawTarget::term_like(Box::new(term.clone())));
        let single = bar(Some(10), "single", Unit::Bytes);
        let grouped = bar_in(&group(), Some(10), "grouped", Unit::Bytes);
        single.tick();
        grouped.tick();
        let drawn = term.text();
        assert!(drawn.contains("single"), "{drawn:?}");
        assert!(drawn.contains("grouped"), "{drawn:?}");

        let held = hand_over_terminal();
        let before = term.text();
        single.inc(5);
        single.tick();
        grouped.inc(5);
        grouped.tick();
        assert_eq!(term.text(), before);
        drop(held);
    }

    /// A retired bar is no longer a member of the screen's group.
    #[test]
    fn a_retired_bar_leaves_the_group() {
        let _lock = PROCESS_SCREEN_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _held = hand_over_terminal();
        let pb = bar(Some(10), "retired", Unit::Bytes);
        assert!(!pb.is_hidden());
        retire(&pb);
        assert!(pb.is_hidden());
    }

    /// Nested hand-overs keep the terminal until the last guard goes, in whatever order.
    #[test]
    fn the_terminal_stays_handed_over_until_the_last_guard_drops() {
        let term = FakeTerm::default();
        let screen = screen_on(&term);
        let pb = screen.bar(Some(10), "weights", Unit::Bytes);
        let first = screen.hand_over();
        let second = screen.hand_over();

        drop(first);
        pb.tick();
        assert!(screen.is_handed_over());
        assert_eq!(term.text(), "");

        drop(second);
        pb.tick();
        assert!(!screen.is_handed_over());
        assert!(term.text().contains("weights"), "{:?}", term.text());
    }

    /// A status line is written past the bars, so the hand-over has to drop it as well.
    #[test]
    fn a_handed_over_terminal_gets_no_status_line() {
        let screen = Screen::hidden();
        let group = screen.0.bars.clone();
        let mut out = Vec::new();
        let held = screen.hand_over();
        screen.write_status(&group, "during", &mut out);
        drop(held);
        screen.write_status(&group, "after", &mut out);
        assert_eq!(out, b"after\n");
    }

    /// A terminal every write to fails, as a closed or full one does.
    #[derive(Debug)]
    struct BrokenTerm;

    fn broken() -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }

    impl TermLike for BrokenTerm {
        fn width(&self) -> u16 {
            80
        }
        fn move_cursor_up(&self, _n: usize) -> std::io::Result<()> {
            broken()
        }
        fn move_cursor_down(&self, _n: usize) -> std::io::Result<()> {
            broken()
        }
        fn move_cursor_right(&self, _n: usize) -> std::io::Result<()> {
            broken()
        }
        fn move_cursor_left(&self, _n: usize) -> std::io::Result<()> {
            broken()
        }
        fn write_line(&self, _s: &str) -> std::io::Result<()> {
            broken()
        }
        fn write_str(&self, _s: &str) -> std::io::Result<()> {
            broken()
        }
        fn clear_line(&self) -> std::io::Result<()> {
            broken()
        }
        fn flush(&self) -> std::io::Result<()> {
            broken()
        }
    }

    /// A terminal that cannot be written to fails no caller and poisons nothing: the next line,
    /// bar and hand-over work as on any other.
    #[test]
    fn a_failed_terminal_write_poisons_nothing() {
        let screen = Screen::new(|| ProgressDrawTarget::term_like(Box::new(BrokenTerm)));
        let group = screen.0.bars.clone();
        let pb = screen.bar(Some(10), "first", Unit::Bytes);
        pb.tick();

        screen.write_status(&group, "a line", &mut Vec::new());
        let mut wrote = false;
        above_bars(&group, || wrote = true);
        assert!(wrote);

        screen.bar(Some(10), "second", Unit::Bytes).tick();
        drop(screen.hand_over());
        pb.finish_and_clear();
        group.remove(&pb);
        screen.write_status(&group, "another line", &mut Vec::new());
    }

    /// A status line on a terminal that draws bars goes to that terminal, above them.
    #[test]
    fn a_status_line_goes_above_the_bars() {
        let term = FakeTerm::default();
        let screen = screen_on(&term);
        let group = screen.0.bars.clone();
        let pb = screen.bar(Some(10), "weights", Unit::Bytes);
        pb.tick();
        let before = term.text().len();
        let mut out = Vec::new();
        screen.write_status(&group, "done", &mut out);
        assert!(out.is_empty(), "the bar ends the line");
        let drawn = term.text()[before..].to_owned();
        let line = drawn.find("done").expect("the line is drawn");
        let bar = drawn.find("weights").expect("the bar is redrawn");
        assert!(line < bar, "{drawn:?}");
    }

    /// With no bar to follow it, the line has to be ended for what is written next.
    #[test]
    fn a_status_line_with_no_bar_below_it_is_ended() {
        let term = FakeTerm::default();
        let screen = screen_on(&term);
        let group = screen.0.bars.clone();
        let mut out = Vec::new();
        screen.write_status(&group, "before any bar", &mut out);
        let done = screen.bar(Some(10), "weights", Unit::Bytes);
        done.tick();
        done.finish_and_clear();
        screen.write_status(&group, "after the last", &mut out);
        assert_eq!(out, b"before any bar\nafter the last\n");
        assert!(!term.text().contains("after the last"), "written twice");
    }

    /// Byte sizes format cleanly across IEC units without reporting small files as `0 MiB`.
    #[test]
    fn format_bytes_formats_iec_units() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1536), "1.5 KiB");
        assert_eq!(format_bytes(48 * 1024 * 1024), "48.0 MiB");
        assert_eq!(format_bytes(7_258_494_566), "6.76 GiB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024 * 1024), "2.00 TiB");
    }

    /// Long labels are middle-truncated cleanly while short labels stay verbatim.
    #[test]
    fn compact_label_preserves_short_and_middle_truncates_long() {
        assert_eq!(compact_label("model.gguf", 32), "model.gguf");
        let long = "UD-Q4_K_XL/Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL-00001-of-00003.gguf";
        let got = compact_label(long, 32);
        assert_eq!(got.chars().count(), 32);
        assert!(got.starts_with("UD-Q4_K_XL/Qwen"), "{got}");
        assert!(got.ends_with("-00003.gguf"), "{got}");
        assert!(got.contains('…'), "{got}");
    }
}
