//! Shared progress-bar style (thin wrapper over `indicatif`) so every long operation — model
//! downloads, weight loading, … — looks identical. Use [`bar`] wherever you need progress.
//!
//! Layout is a single auto-width line: details on the left/right, the bar fills the middle:
//! ```text
//! label   92% [█████████████████████████▓░░] 37/40 layers (3s)
//! label   50% [█████████████▓░░░░░░░░░░░░░░] 4.2 GiB/8.4 GiB (180 MiB/s, ETA 23s)
//! ```

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::io::{IsTerminal, Write as _};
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

/// A consistently-styled, auto-width progress bar.
///
/// - `total: Some(n)` → a full-width bar; `None` → a spinner (unknown length).
/// - `label` is the left-most field (the `{msg}`).
/// - Hidden when stderr isn't a TTY (piped output, `infr serve`) so it never spams logs.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn bar(total: Option<u64>, label: &str, unit: Unit) -> ProgressBar {
    if !std::io::stderr().is_terminal() {
        return ProgressBar::hidden();
    }
    let pb = styled_hidden(total, label, unit);
    pb.set_draw_target(ProgressDrawTarget::stderr());
    pb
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

/// A set of bars that share the terminal, one line each.
///
/// Needed as soon as two things make progress at the same time — `infr pull` fetching several
/// shards of a split model concurrently. Independent [`bar`]s all address the same last line of
/// the terminal and overwrite each other's output; a group gives each of its bars a line and
/// redraws them together.
///
/// Hidden off a TTY, exactly like [`bar`] — and the hiding propagates to every bar added with
/// [`bar_in`], because `MultiProgress::add` REPLACES a bar's own draw target with the group's.
pub fn group() -> MultiProgress {
    if std::io::stderr().is_terminal() {
        MultiProgress::new()
    } else {
        MultiProgress::with_draw_target(ProgressDrawTarget::hidden())
    }
}

/// A [`bar`] that draws as one line of `group`.
pub fn bar_in(group: &MultiProgress, total: Option<u64>, label: &str, unit: Unit) -> ProgressBar {
    group.add(styled_hidden(total, label, unit))
}

/// An indeterminate status spinner inside `group`, ticking automatically while visible. Call
/// `ProgressBar::disable_steady_tick` before finishing or abandoning it.
pub fn spinner_in(group: &MultiProgress, label: &str) -> ProgressBar {
    let pb = group.add(styled_hidden(None, label, Unit::Items("")));
    if !pb.is_hidden() {
        pb.enable_steady_tick(Duration::from_millis(80));
    }
    pb
}

/// Print one clean human-facing status line to stderr, suspended cleanly around any active bars in
/// `group` and always terminated with a newline.
pub fn status_line(group: &MultiProgress, msg: &str) {
    group.suspend(|| {
        let _ = writeln!(std::io::stderr(), "{msg}");
    });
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
    use indicatif::TermLike;
    use std::sync::Mutex;

    /// A fake terminal that keeps everything written to it, so a test can read what the bars drew.
    /// `cargo test` captures stderr and `Term::is_term()` is false there, which would make every
    /// real draw target hidden and every assertion below vacuous.
    #[derive(Debug, Default, Clone)]
    struct FakeTerm {
        written: std::sync::Arc<Mutex<String>>,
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
