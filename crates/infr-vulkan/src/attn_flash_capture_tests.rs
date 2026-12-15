//! The coopmat flash prefill's error on REAL attention inputs, plain against its
//! `attn_flash.fresh_acc` twin (`_fa`): a diagnosis for why the twin helps on some models' real
//! data and not on others' at the same attention shape (`attn_flash_few_rows_tests` has the
//! synthetic-input case and the bias's background, `B-RDNA4-COOPMAT-ACCUM` and
//! `B-RADV-RDNA4-FLASH-FEW-ROWS` in `docs/backlog.md` the rest).
//!
//! The test makes no claim about the bias; it prints it. It asserts only that it ran: every build
//! dispatched the kernel its pins promise (plain or `_fa`, the grid and split count the policy
//! gives), every output is finite and the f64 reference compared a nonzero number of elements.
//!
//! The inputs come from `infr-llama/tests/facap_capture.rs`, run first (it needs the model loader,
//! which this crate cannot depend on): the CPU reference's Q (after RoPE and q-norm), K and V of
//! one layer for the CPU's last multi-row prefill chunk of the deep gate's prompt, rounded to f16
//! (the format is `infr_testkit::facap`'s). The module doc of that test says how faithful they are
//! to what the GPU kernel reads, and that the chunk ends one position before the prompt does. The
//! kernel is run on the last `rows` rows of that chunk (row `i` attends to the keys up to its own
//! position, as the kernel does), once per build, and compared with an f64 reference over the same
//! f16 values.
//!
//! Knobs: `INFR_FACAP_MODEL`, `INFR_FACAP_DEPTH` and `INFR_FACAP_LAYER`, as the capture's, name
//! the file; `INFR_FACAP_ROWS`, comma separated, is the row counts run (default
//! [`DEFAULT_ROWS`]). A run that names any knob and would compare nothing (no capture file, no
//! row count that fits the captured chunk, a head dim other than 128) fails with the reason; with
//! none named it prints `skip:`. A device without the f16 cooperative matrix tier skips either
//! way: that is the hardware, not the request.
//!
//! Output, one greppable line per case, prefix `FACAP`:
//!
//! - `FACAP err ... build=<label> kernel=<dispatched name> head=<h|all> mean_err=... se=... z=...
//!   mean_abs_err=... max_abs_err=... mean_abs_o=...`: the signed mean of `out - f64` with its
//!   standard error and z (`attn_mrows_tests::bias` over per-(row, head) means, and `z_score`,
//!   the definitions the pooled checks of the other flash tests use), the mean and the max of the
//!   absolute error, and the mean `|f64|` the error is to be read against. `all` pools the heads.
//! - `FACAP bias ... kind=<Sg|Fold|Warp>`: the pooled signed means of the plain build and its
//!   twin side by side, and the twin's over the plain's.
//! - `FACAP inputs ... head=<h|all>`: what could explain a head's behaviour, over the rows run:
//!   the max logit and the logit range (max - min) of the scaled scores, the softmax entropy
//!   (nats), the largest weight, the weight on key 0 (the attention sink), the weight on the last
//!   [`RECENT_KEYS`] keys, and `sum_j w_j mean_x |v_jx|`, the output's magnitude scale. Each is the
//!   mean over the rows.
#[cfg(test)]
mod tests {
    use crate::attn_flash_few_rows_tests::tests::{
        assert_pick, builds, case_pick, run_flash, Build, FlashRun,
    };
    use crate::attn_mrows_tests::tests::{bias, reference, z_score};
    use infr_testkit::facap::{self, Capture};

    /// Row counts run when `INFR_FACAP_ROWS` is not set: 5 is below `attn_flash.min_rows`'s
    /// default (the few-rows regime, where the flash route is a tuning choice), 16 and 64 are a
    /// tile fraction and a whole tile. The captured chunk is the remainder of the deep prompt's
    /// keys after the CPU's full-height chunks, so a taller tail than it holds is not available;
    /// `INFR_FACAP_ROWS` names others, up to the captured chunk's rows.
    const DEFAULT_ROWS: [usize; 3] = [5, 16, 64];
    /// Keys at the end of the cache whose weight the inputs lines report as recency.
    const RECENT_KEYS: usize = 128;
    /// What one (row, head)'s attention looks like: see the module doc's inputs line.
    #[derive(Clone, Copy, Default)]
    struct InputStat {
        max_logit: f64,
        range: f64,
        entropy: f64,
        top_weight: f64,
        sink_weight: f64,
        recent_weight: f64,
        v_scale: f64,
    }

    /// [`InputStat`] of the `rows` last rows of `c`, head `h`, in f64: `[row]`.
    fn input_stats(c: &Capture, h: usize, rows: usize) -> Vec<InputStat> {
        let (nh, nkv, hd) = (c.n_head, c.n_kv, c.head_dim);
        let scale = f64::from(c.scale);
        let kvh = h / (nh / nkv);
        let first = c.rows - rows;
        (0..rows)
            .map(|i| {
                let n = c.kv_len - rows + i + 1;
                let qb = ((first + i) * nh + h) * hd;
                let s: Vec<f64> = (0..n)
                    .map(|j| {
                        let kb = (j * nkv + kvh) * hd;
                        (0..hd)
                            .map(|x| f64::from(c.q[qb + x]) * f64::from(c.k[kb + x]))
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mn = s.iter().copied().fold(f64::INFINITY, f64::min);
                let l: f64 = s.iter().map(|x| (x - mx).exp()).sum();
                let mut st = InputStat {
                    max_logit: mx,
                    range: mx - mn,
                    ..InputStat::default()
                };
                for (j, x) in s.iter().enumerate() {
                    let w = (x - mx).exp() / l;
                    if w > 0.0 {
                        st.entropy -= w * w.ln();
                    }
                    st.top_weight = st.top_weight.max(w);
                    if j == 0 {
                        st.sink_weight = w;
                    }
                    if j + RECENT_KEYS >= n {
                        st.recent_weight += w;
                    }
                    let vb = (j * nkv + kvh) * hd;
                    st.v_scale +=
                        w * (0..hd).map(|x| f64::from(c.v[vb + x]).abs()).sum::<f64>() / hd as f64;
                }
                st
            })
            .collect()
    }

    fn mean_stat(rows: &[InputStat]) -> InputStat {
        let n = rows.len() as f64;
        let mut m = InputStat::default();
        for s in rows {
            m.max_logit += s.max_logit / n;
            m.range += s.range / n;
            m.entropy += s.entropy / n;
            m.top_weight += s.top_weight / n;
            m.sink_weight += s.sink_weight / n;
            m.recent_weight += s.recent_weight / n;
            m.v_scale += s.v_scale / n;
        }
        m
    }

    /// Error of a build's output against the f64 reference over a set of elements, grouped by
    /// `head_dim` (one group per (row, head)), as `attn_mrows_tests::bias` takes it.
    #[derive(Default, Clone)]
    struct ErrStat {
        /// `out - f64`, in groups of `head_dim`.
        signed: Vec<f64>,
        max_abs: f64,
        sum_abs: f64,
        sum_abs_o: f64,
    }

    impl ErrStat {
        fn add(&mut self, got: f32, want: f64) {
            let e = f64::from(got) - want;
            self.signed.push(e);
            self.max_abs = self.max_abs.max(e.abs());
            self.sum_abs += e.abs();
            self.sum_abs_o += want.abs();
        }

        /// Pool another set whose length is a whole number of groups.
        fn merge(&mut self, o: &ErrStat) {
            self.signed.extend_from_slice(&o.signed);
            self.max_abs = self.max_abs.max(o.max_abs);
            self.sum_abs += o.sum_abs;
            self.sum_abs_o += o.sum_abs_o;
        }

        fn mean_abs(&self) -> f64 {
            self.sum_abs / self.signed.len() as f64
        }

        /// The signed mean and its standard error over the (row, head) groups.
        fn bias(&self, hd: usize) -> (f64, f64) {
            bias(&self.signed, hd)
        }

        fn fmt(&self, hd: usize) -> String {
            let b = self.bias(hd);
            format!(
                "mean_err={:+.4e} se={:.3e} z={:+.2} mean_abs_err={:.4e} max_abs_err={:.4e} \
                 mean_abs_o={:.4e}",
                b.0,
                b.1,
                z_score(b),
                self.mean_abs(),
                self.max_abs,
                self.sum_abs_o / self.signed.len() as f64
            )
        }
    }

    /// The per-head error of `run` against `want`, both `[rows, nh, hd]`: `[head]`.
    fn head_errors(
        run: &FlashRun,
        want: &[f64],
        rows: usize,
        nh: usize,
        hd: usize,
    ) -> Vec<ErrStat> {
        assert_eq!(run.out.len(), rows * nh * hd);
        assert_eq!(want.len(), run.out.len());
        let mut per = vec![ErrStat::default(); nh];
        for i in 0..rows {
            for (h, st) in per.iter_mut().enumerate() {
                let at = (i * nh + h) * hd;
                for x in 0..hd {
                    st.add(run.out[at + x], want[at + x]);
                }
            }
        }
        per
    }

    /// Read the capture the knobs name. `Ok(None)` is a plain skip (printed): nothing was asked
    /// for and nothing is there. A knob that was set and a file that is missing is an `Err`.
    fn load_capture(name: &str, knobs: &facap::Knobs) -> Result<Option<Capture>, String> {
        let file = knobs
            .file()
            .ok_or("the home directory is unknown, so the capture directory is too")?;
        match std::fs::read(&file) {
            Ok(bytes) => Ok(Some(Capture::read(&bytes))),
            Err(e) if knobs.explicit => Err(format!(
                "no capture at {} ({e}); run infr-llama's facap_capture test with the same knobs",
                file.display()
            )),
            Err(_) => {
                eprintln!(
                    "skip: {name}: no capture at {} (run infr-llama's facap_capture test first)",
                    file.display()
                );
                Ok(None)
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU with f16 cooperative matrices, and the capture of \
                facap_capture.rs in the infr-facap cache directory"]
    fn facap_flash_prefill_error_on_real_attention_inputs() {
        const NAME: &str = "facap_flash_prefill_error_on_real_attention_inputs";
        let knobs = facap::Knobs::parse(
            std::env::var("INFR_FACAP_MODEL").ok(),
            std::env::var("INFR_FACAP_DEPTH").ok(),
            std::env::var("INFR_FACAP_LAYER").ok(),
        );
        let rows_knob = facap::parse_rows(std::env::var("INFR_FACAP_ROWS").ok());
        let asked = knobs.explicit || rows_knob.is_some();
        let c = match load_capture(NAME, &knobs) {
            Ok(Some(c)) => c,
            Ok(None) => return,
            Err(e) => panic!("{NAME}: {e}"),
        };
        assert_eq!(
            (c.layer, c.n_layer > c.layer),
            (knobs.layer, true),
            "{NAME}: the file's header names layer {} of {}, not the knobs' layer {}: renamed or \
             copied file",
            c.layer,
            c.n_layer,
            knobs.layer
        );
        let (nh, nkv, hd, kv_len) = (c.n_head, c.n_kv, c.head_dim, c.kv_len);
        if hd != 128 {
            assert!(
                !asked,
                "{NAME}: the coopmat flash builds are head dim 128, this capture is {hd}"
            );
            eprintln!("skip: {NAME}: the coopmat flash builds are head dim 128, this is {hd}");
            return;
        }
        assert!(
            (f64::from(c.scale) - 1.0 / (hd as f64).sqrt()).abs() < 1e-7,
            "the captured score scale {} is not 1/sqrt({hd}), which the kernel and the f64 \
             reference assume",
            c.scale
        );
        let mut rows_list = rows_knob.clone().unwrap_or_else(|| DEFAULT_ROWS.to_vec());
        rows_list.retain(|&r| {
            let ok = (1..=c.rows).contains(&r);
            if !ok {
                eprintln!("skip: rows {r}: the captured chunk has {} rows", c.rows);
            }
            ok
        });
        let Some(&max_rows) = rows_list.iter().max() else {
            assert!(
                rows_knob.is_none(),
                "{NAME}: none of INFR_FACAP_ROWS fits the captured chunk of {} rows",
                c.rows
            );
            eprintln!("skip: {NAME}: no row count fits the captured chunk");
            return;
        };

        let builds = builds();
        if !crate::test_has_f16_coopmat(&builds[0].be, NAME) {
            return;
        }
        let dev = &builds[0].be.tuning_report().device;
        let tag = format!(
            "model={} layer={} n_layer={} depth={} kv={kv_len} nh={nh}/{nkv} device={:?} arch={}",
            knobs.model, knobs.layer, c.n_layer, knobs.depth, dev.name, dev.arch
        );
        println!(
            "FACAP run {tag} captured_rows={} rows={rows_list:?}",
            c.rows
        );

        // The f64 reference and the input statistics for the last `max_rows` rows; a smaller
        // row count is the same rows' tail (row `i` attends over the same keys either way).
        let q_all = &c.q[(c.rows - max_rows) * nh * hd..];
        let want = reference((q_all, &c.k, &c.v), max_rows, kv_len, nh, nkv, hd);
        let stats: Vec<Vec<InputStat>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..nh)
                .map(|h| {
                    let c = &c;
                    s.spawn(move || input_stats(c, h, max_rows))
                })
                .collect();
            handles.into_iter().map(|t| t.join().unwrap()).collect()
        });

        let mut compared = 0usize;
        for &rows in &rows_list {
            let rtag = format!("{tag} rows={rows}");
            let q = &c.q[(c.rows - rows) * nh * hd..];
            let skip = max_rows - rows;
            let mut pooled: Vec<(String, ErrStat)> = Vec::new();
            for build in &builds {
                let Some(pick) = case_pick(build, (rows, kv_len, nh, nkv)) else {
                    continue;
                };
                let run = run_flash(&build.be, (q, &c.k, &c.v), rows, kv_len, nh, nkv, hd);
                assert_pick(&rtag, &build.be, &run, pick, (rows, kv_len, nh, nkv));
                assert_eq!(
                    run.kernel.ends_with("_fa"),
                    build.fresh,
                    "{rtag}: {} dispatched {}",
                    build.label(),
                    run.kernel
                );
                assert!(
                    run.out.iter().all(|x| x.is_finite()),
                    "{rtag}: {} produced a non-finite output",
                    build.label()
                );
                let per = head_errors(&run, &want.o[skip * nh * hd..], rows, nh, hd);
                let mut all = ErrStat::default();
                for (h, st) in per.iter().enumerate() {
                    println!(
                        "FACAP err {rtag} build={} kernel={} head={h} {}",
                        build.label(),
                        run.kernel,
                        st.fmt(hd)
                    );
                    all.merge(st);
                }
                println!(
                    "FACAP err {rtag} build={} kernel={} head=all {}",
                    build.label(),
                    run.kernel,
                    all.fmt(hd)
                );
                compared += all.signed.len();
                pooled.push((build.label(), all));
            }
            report_bias(&rtag, &builds, &pooled, hd);

            for (h, per_head) in stats.iter().enumerate() {
                println!(
                    "FACAP inputs {rtag} head={h} {}",
                    fmt_inputs(&mean_stat(&per_head[skip..]))
                );
            }
            let pooled_rows: Vec<InputStat> = stats
                .iter()
                .flat_map(|s| s[skip..].iter().copied())
                .collect();
            println!(
                "FACAP inputs {rtag} head=all {}",
                fmt_inputs(&mean_stat(&pooled_rows))
            );
        }
        assert!(compared > 0, "the f64 reference compared no element");
    }

    /// The `FACAP bias` lines: each kind's plain and `_fa` pooled signed means side by side.
    fn report_bias(rtag: &str, builds: &[Build], pooled: &[(String, ErrStat)], hd: usize) {
        for b in builds.iter().filter(|b| !b.fresh) {
            let plain = pooled.iter().find(|(l, _)| *l == b.label());
            let twin = pooled
                .iter()
                .find(|(l, _)| *l == format!("{}_fa", b.label()));
            if let (Some((_, p)), Some((_, t))) = (plain, twin) {
                let (pb, tb) = (p.bias(hd), t.bias(hd));
                println!(
                    "FACAP bias {rtag} kind={:?} plain_mean_err={:+.4e} plain_z={:+.2} \
                     fa_mean_err={:+.4e} fa_z={:+.2} fa_over_plain={:.3} \
                     plain_mean_abs_err={:.4e} fa_mean_abs_err={:.4e}",
                    b.kind,
                    pb.0,
                    z_score(pb),
                    tb.0,
                    z_score(tb),
                    tb.0 / pb.0,
                    p.mean_abs(),
                    t.mean_abs()
                );
            }
        }
    }

    fn fmt_inputs(s: &InputStat) -> String {
        format!(
            "max_logit={:.3} logit_range={:.3} entropy={:.3} top_weight={:.4} sink_weight={:.4} \
             recent{RECENT_KEYS}_weight={:.4} v_scale={:.4e}",
            s.max_logit,
            s.range,
            s.entropy,
            s.top_weight,
            s.sink_weight,
            s.recent_weight,
            s.v_scale
        )
    }
}
