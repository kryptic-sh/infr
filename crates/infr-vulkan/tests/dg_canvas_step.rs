#![cfg(not(target_os = "macos"))]
// DiffusionGemma's canvas step kernel (`dg_canvas_step.comp`, `Backend::canvas_step`) against
// `infr_core::eb_step::canvas_step`, the reference the host loop runs — the same acceptance, the
// same renoise choice, the same stop test, and the f64 entropy bound in the host's own operation
// order. A divergence here means the kernel, not the reference, is wrong.
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::eb_step::{
    CanvasStepBufs, STATE_WORDS, StepInput, StepParams, StepState, canvas_step, outcome_from,
};
use infr_vulkan::VulkanBackend;

/// Deterministic LCG for reproducible test inputs (a generator of its own, so the sequence stays
/// local to this test).
struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 40) as u32
    }
}

/// The buffers one step reads and writes, on the device and beside it.
struct StepBuffers {
    entropy: Box<dyn Buffer>,
    argmax: Box<dyn Buffer>,
    sampled: Box<dyn Buffer>,
    renoise: Box<dyn Buffer>,
    prev_argmax: Box<dyn Buffer>,
    state_in: Box<dyn Buffer>,
    state_out: Box<dyn Buffer>,
    canvas_out: Box<dyn Buffer>,
    accepted: Box<dyn Buffer>,
}

impl StepBuffers {
    fn alloc(be: &VulkanBackend, rows: usize) -> Self {
        let rows_bytes = rows * 4;
        let state_bytes = STATE_WORDS * 4;
        let one = |bytes: usize, what: &str| {
            be.alloc(bytes, BufferUsage::Readback)
                .unwrap_or_else(|e| panic!("alloc {what}: {e}"))
        };
        Self {
            entropy: one(rows_bytes, "entropy"),
            argmax: one(rows_bytes, "argmax"),
            sampled: one(rows_bytes, "sampled"),
            renoise: one(rows_bytes, "renoise"),
            prev_argmax: one(rows_bytes, "prev_argmax"),
            state_in: one(state_bytes, "state_in"),
            state_out: one(state_bytes, "state_out"),
            canvas_out: one(rows_bytes, "canvas_out"),
            accepted: one(rows_bytes, "accepted"),
        }
    }

    fn upload(&self, be: &VulkanBackend, input: &StepInput<'_>, state: StepState) {
        let up = |buf: &dyn Buffer, bytes: &[u8], what: &str| {
            be.upload(buf, bytes)
                .unwrap_or_else(|e| panic!("upload {what}: {e}"))
        };
        up(
            self.entropy.as_ref(),
            bytemuck::cast_slice(input.entropy),
            "entropy",
        );
        up(
            self.argmax.as_ref(),
            bytemuck::cast_slice(input.argmax),
            "argmax",
        );
        up(
            self.sampled.as_ref(),
            bytemuck::cast_slice(input.sampled),
            "sampled",
        );
        up(
            self.renoise.as_ref(),
            bytemuck::cast_slice(input.renoise),
            "renoise",
        );
        // Without a previous step the buffer is whatever it was: the kernel must not read it.
        let prev: &[u32] = input.prev_argmax.unwrap_or(input.argmax);
        up(
            self.prev_argmax.as_ref(),
            bytemuck::cast_slice(prev),
            "prev_argmax",
        );
        up(
            self.state_in.as_ref(),
            bytemuck::cast_slice(&state.words()),
            "state_in",
        );
    }

    fn bufs(&self) -> CanvasStepBufs<'_> {
        CanvasStepBufs {
            entropy: self.entropy.as_ref(),
            argmax: self.argmax.as_ref(),
            sampled: self.sampled.as_ref(),
            renoise: self.renoise.as_ref(),
            prev_argmax: self.prev_argmax.as_ref(),
            state_in: self.state_in.as_ref(),
            state_out: self.state_out.as_ref(),
            canvas_out: self.canvas_out.as_ref(),
            accepted: self.accepted.as_ref(),
        }
    }
}

/// One device step against the reference on the same inputs, comparing every output: the next
/// canvas, the accepted mask, each state word, and the stop decision.
fn check_step(
    be: &VulkanBackend,
    bufs: &StepBuffers,
    input: &StepInput<'_>,
    state: StepState,
) -> infr_core::eb_step::StepOutcome {
    let params = input.params;
    be.canvas_step(&bufs.bufs(), &params)
        .expect("the kernel ran");
    let rows = params.rows;
    let mut canvas = vec![0i32; rows];
    be.download(
        bufs.canvas_out.as_ref(),
        bytemuck::cast_slice_mut(&mut canvas),
    )
    .expect("download canvas");
    let mut accepted = vec![0f32; rows];
    be.download(
        bufs.accepted.as_ref(),
        bytemuck::cast_slice_mut(&mut accepted),
    )
    .expect("download accepted");
    let mut words = [0f32; STATE_WORDS];
    be.download(
        bufs.state_out.as_ref(),
        bytemuck::cast_slice_mut(&mut words),
    )
    .expect("download state");
    let got = outcome_from(&accepted, &words);

    let want = canvas_step(input, state);
    let case = format!(
        "rows {} bound {} state {state:?} entropy {:?}",
        params.rows, params.bound, input.entropy
    );
    assert_eq!(
        canvas,
        want.canvas.iter().map(|&t| t as i32).collect::<Vec<_>>(),
        "the next canvas differs from the reference ({case}; got accepted {:?}, want {:?})",
        got.accepted,
        want.accepted
    );
    assert_eq!(
        got.accepted, want.accepted,
        "the accepted mask differs ({case})"
    );
    assert_eq!(got.stop, want.stop, "the stop decision differs ({case})");
    assert_eq!(
        got.stable, want.stable,
        "the stability decision differs ({case})"
    );
    assert_eq!(
        got.confident, want.confident,
        "the confidence differs ({case})"
    );
    assert_eq!(
        got.n_accepted, want.n_accepted,
        "the accepted count differs ({case})"
    );
    // Bit for bit, on the bits (a NaN from the row's NaN has no payload to compare).
    if want.mean_entropy.is_nan() {
        assert!(
            got.mean_entropy.is_nan(),
            "the mean entropy is not a NaN ({case})"
        );
    } else {
        assert_eq!(
            got.mean_entropy.to_bits(),
            want.mean_entropy.to_bits(),
            "the mean entropy differs ({} against {}, {case})",
            got.mean_entropy,
            want.mean_entropy
        );
    }
    assert_eq!(
        got.state, want.state,
        "the held/prev state differs ({case})"
    );
    got
}

/// The kernel reproduces the reference for canvases of one row, eight rows and a full 256-row
/// workgroup: distinct entropies, ties, a negative fp-noise entropy, a NaN, negative zero, and
/// entropies placed so the f64 bound's crossing falls inside the sorted order.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn dg_canvas_step_matches_the_reference() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    assert!(be.device_canvas_step(1), "the card runs the canvas step");
    assert!(!be.device_canvas_step(0), "no rows is refused");
    assert!(
        !be.device_canvas_step(infr_core::eb_step::MAX_ROWS + 1),
        "a canvas past the kernel's workgroup is refused"
    );

    let mut lcg = Lcg(0x5eed);
    for rows in [1usize, 8, 33, 256] {
        let bufs = StepBuffers::alloc(&be, rows);
        // Entropies spread over a small range, a few tied, one NaN, one fp-noise negative, one
        // negative zero: exactly the rows the order and the bound are delicate about.
        let mut entropy: Vec<f32> = (0..rows)
            .map(|_| (lcg.next_u32() % 4096) as f32 / 512.0)
            .collect();
        let sampled: Vec<u32> = (0..rows).map(|_| lcg.next_u32() % 1000).collect();
        let argmax: Vec<u32> = (0..rows).map(|_| lcg.next_u32() % 1000).collect();
        let renoise: Vec<u32> = (0..rows).map(|_| lcg.next_u32() % 1000).collect();
        if rows >= 8 {
            entropy[1] = entropy[0];
            entropy[2] = f32::NAN;
            entropy[3] = -1e-7;
            entropy[4] = -0.0;
            entropy[5] = 0.0;
            entropy[6] = entropy[0];
        }
        // Bounds taken from the sorted prefix sums, so each case's crossing lands on the
        // boundary the f64 accumulation decides.
        let order = infr_core::eb_step::entropy_order(&entropy);
        let mut prefix = Vec::with_capacity(rows);
        let mut cum = 0f64;
        for &pos in &order {
            cum += entropy[pos] as f64;
            prefix.push(cum as f32);
        }
        let total: f32 = entropy.iter().filter(|e| !e.is_nan()).sum();
        let bounds = [
            0.0f32,
            prefix[0],
            prefix[rows / 2],
            prefix[rows - 1],
            total / rows as f32,
            total,
        ];
        for (i, &bound) in bounds.iter().enumerate() {
            let params = StepParams {
                rows,
                bound,
                confidence_threshold: total / rows as f32,
                stability_threshold: 1 + (i % 3),
            };
            for have_prev in [false, true] {
                let prev = have_prev.then_some(argmax.as_slice());
                let input = StepInput {
                    entropy: &entropy,
                    argmax: &argmax,
                    sampled: &sampled,
                    renoise: &renoise,
                    prev_argmax: prev,
                    params,
                };
                let state = StepState { held: i, have_prev };
                bufs.upload(&be, &input, state);
                let got = check_step(&be, &bufs, &input, state);
                if have_prev && rows >= 8 {
                    assert!(got.stable, "an unchanged argmax is stable");
                }
            }
        }
    }
}

/// A step whose argmax differs in one row is not stable, and one differing in none is: the
/// stability comparison reads the whole canvas from the previous slot.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn dg_canvas_step_compares_the_whole_previous_argmax() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let rows = 64usize;
    let bufs = StepBuffers::alloc(&be, rows);
    let entropy = vec![0.5f32; rows];
    let argmax: Vec<u32> = (0..rows as u32).collect();
    let sampled: Vec<u32> = (100..100 + rows as u32).collect();
    let renoise: Vec<u32> = (200..200 + rows as u32).collect();
    let params = StepParams {
        rows,
        bound: 100.0,
        confidence_threshold: 1.0,
        stability_threshold: 1,
    };
    for (what, prev, stable) in [
        ("identical", argmax.clone(), true),
        (
            "the last row differs",
            {
                let mut p = argmax.clone();
                p[rows - 1] += 1;
                p
            },
            false,
        ),
        (
            "the first row differs",
            {
                let mut p = argmax.clone();
                p[0] += 1;
                p
            },
            false,
        ),
    ] {
        let input = StepInput {
            entropy: &entropy,
            argmax: &argmax,
            sampled: &sampled,
            renoise: &renoise,
            prev_argmax: Some(&prev),
            params,
        };
        let state = StepState {
            held: 0,
            have_prev: true,
        };
        bufs.upload(&be, &input, state);
        let got = check_step(&be, &bufs, &input, state);
        assert_eq!(got.stable, stable, "{what}");
        assert_eq!(got.stop, stable, "{what}: a stable confident step stops");
    }
}

/// NaN and infinite inputs answer as the host's ordered comparison does: a NaN row (either sign)
/// or an infinite row stops the scan where the host stops it, a NaN or `-inf` bound admits
/// nothing, and a `+inf` bound admits every finite entropy. This card's emulated f64 does not
/// carry a NaN through its own arithmetic (`docs/known-issues.md`), so the kernel tests the f32
/// inputs directly; every case is still compared against the reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn dg_canvas_step_holds_the_host_ordered_comparison_on_nan_and_inf() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let rows = 2usize;
    let bufs = StepBuffers::alloc(&be, rows);
    let argmax = [1u32, 2];
    let sampled = [11u32, 12];
    let renoise = [21u32, 22];
    let cases: [(&str, [f32; 2], f32, usize); 9] = [
        ("a NaN row after a finite one", [0.5, f32::NAN], 100.0, 1),
        ("a NaN row first", [f32::NAN, 0.5], 100.0, 1),
        ("a negative-NaN row sorts first", [-f32::NAN, 0.5], 100.0, 0),
        ("a +inf entropy row", [0.5, f32::INFINITY], 100.0, 1),
        ("a -inf entropy row", [0.5, f32::NEG_INFINITY], 100.0, 0),
        ("a NaN bound admits nothing", [0.5, 0.5], f32::NAN, 0),
        (
            "a +inf bound admits every finite row",
            [0.5, 0.5],
            f32::INFINITY,
            2,
        ),
        (
            "a -inf bound admits nothing",
            [0.5, 0.5],
            f32::NEG_INFINITY,
            0,
        ),
        (
            "a NaN row under a +inf bound",
            [0.5, f32::NAN],
            f32::INFINITY,
            1,
        ),
    ];
    for (what, entropy, bound, want_accepted) in cases {
        let params = StepParams {
            rows,
            bound,
            confidence_threshold: 1.0,
            stability_threshold: 1,
        };
        let input = StepInput {
            entropy: &entropy,
            argmax: &argmax,
            sampled: &sampled,
            renoise: &renoise,
            prev_argmax: None,
            params,
        };
        bufs.upload(&be, &input, StepState::default());
        let got = check_step(&be, &bufs, &input, StepState::default());
        assert_eq!(got.n_accepted, want_accepted, "{what}");
    }
}
