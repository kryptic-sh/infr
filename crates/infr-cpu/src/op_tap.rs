//! A test tap on the shape of the graphs the CPU executes: the row count of every
//! `Op::Attention` and `Op::Mla`, the shape of every `Op::MulVec`, the rows and first position of
//! every `Op::AttnTemp`, and the row count and table
//! dtype of every `Op::EmbedGather`. Off unless a test starts it on the thread that executes the
//! graphs, and then it only copies what the ops carry anyway. (The attention-input capture, behind
//! the `facap` feature, is the exception: it copies one layer's Q and a whole KV prefix, which a
//! test asks for by name.) It exists so a test can see how a
//! prompt was cut into graphs (one row per graph, or chunks of several), whether the embedding was
//! gathered in the graph, and which ops a model emitted around its attention, which the outputs
//! cannot show when the two ways are meant to compute the same bits.

use infr_core::DType;
use std::cell::RefCell;

/// One op the tap saw, in execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TappedOp {
    /// An `Op::Attention` over `rows` query rows.
    Attention { rows: u32 },
    /// An `Op::EmbedGather` of `rows` rows out of a table stored as `table`.
    EmbedGather { rows: u32, table: DType },
    /// An `Op::Mla` over `rows` query rows.
    Mla { rows: u32 },
    /// An `Op::MulVec` scaling `rows` rows of `n`.
    MulVec { rows: u32, n: u32 },
    /// An `Op::AttnTemp` over `rows` rows, the first at position `pos`.
    AttnTemp { rows: u32, pos: u32 },
}

thread_local! {
    static OPS: RefCell<Option<Vec<TappedOp>>> = const { RefCell::new(None) };
}

/// Start recording on this thread, dropping anything recorded before.
pub fn start() {
    OPS.with(|o| *o.borrow_mut() = Some(Vec::new()));
}

/// Stop recording and return every op recorded since [`start`], in execution order.
pub fn take() -> Vec<TappedOp> {
    OPS.with(|o| o.borrow_mut().take().unwrap_or_default())
}

pub(crate) fn record(op: TappedOp) {
    OPS.with(|o| {
        if let Some(v) = o.borrow_mut().as_mut() {
            v.push(op);
        }
    });
}

#[cfg(feature = "facap")]
thread_local! {
    static ATTN: RefCell<Option<AttnTap>> = const { RefCell::new(None) };
}

/// One `Op::Attention`'s inputs as the CPU executed them, widened to f32 and copied out by
/// [`start_attention_capture`]'s tap.
#[cfg(feature = "facap")]
#[derive(Clone, Debug)]
pub struct AttnCapture {
    /// Query rows of the op.
    pub rows: usize,
    /// Keys the op attended over (its `kv_len`).
    pub kv_len: usize,
    /// Query heads.
    pub n_head: usize,
    /// KV heads.
    pub n_kv: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// The op's score scale.
    pub scale: f32,
    /// `[rows, n_head, head_dim]`: the query as the graph computed it (after RoPE and any q-norm),
    /// before any emulation rounding.
    pub q: Vec<f32>,
    /// `[kv_len, n_kv, head_dim]`: the K cache rows `0..kv_len`.
    pub k: Vec<f32>,
    /// `[kv_len, n_kv, head_dim]`: the V cache rows `0..kv_len`.
    pub v: Vec<f32>,
}

/// Which `Op::Attention` the capture wants.
#[cfg(feature = "facap")]
struct AttnTap {
    /// Layers of the model: the distinct K caches the attention ops must name in all.
    n_layer: usize,
    /// The layer wanted: the index of its K cache in the order the caches first appear.
    layer: usize,
    /// Keys the wanted op attends over, at least.
    kv_len: usize,
    /// Every distinct K cache tensor seen, in order of first appearance: a layer's index. The ids
    /// are local to each graph, so this assumes every graph declares its caches at the same ids;
    /// a run where they differ shows as more caches than layers and is refused, not renumbered.
    k_caches: Vec<u32>,
    seen: usize,
    /// The first reason the capture cannot be trusted, reported by [`take_attention_capture`].
    refusal: Option<String>,
    found: Option<AttnCapture>,
}

#[cfg(feature = "facap")]
impl AttnTap {
    /// Count the `Op::Attention` about to run, whose K cache is `k_cache`, and say whether it is
    /// the wanted one. `unsupported` names what in the op the capture does not model (a mask,
    /// sinks, a key bias, a compressed segment, a chunk not ending at its keys); a wanted op with
    /// one is refused, not captured.
    fn wanted(
        &mut self,
        rows: usize,
        kv_len: usize,
        k_cache: u32,
        unsupported: Option<&str>,
    ) -> bool {
        self.seen += 1;
        let layer = match self.k_caches.iter().position(|&k| k == k_cache) {
            Some(i) => i,
            None => {
                self.k_caches.push(k_cache);
                self.k_caches.len() - 1
            }
        };
        let wanted = layer == self.layer && rows > 1 && kv_len >= self.kv_len;
        if let (true, Some(what)) = (wanted, unsupported) {
            self.refusal.get_or_insert(format!(
                "the attention op of layer {layer} has {what}, which the capture does not model"
            ));
            return false;
        }
        wanted
    }

    /// An error unless the ops seen name exactly `n_layer` K caches and are whole passes of them:
    /// the layer index is unreliable otherwise.
    fn check(&self) -> Result<(), String> {
        if let Some(r) = &self.refusal {
            return Err(r.clone());
        }
        if self.k_caches.len() != self.n_layer {
            return Err(format!(
                "the attention ops named {} distinct K caches, not the model's {} layers: the \
                 layer index is unreliable",
                self.k_caches.len(),
                self.n_layer
            ));
        }
        if !self.seen.is_multiple_of(self.n_layer) {
            return Err(format!(
                "{} attention ops are not whole passes of {} layers: the layer index is \
                 unreliable",
                self.seen, self.n_layer
            ));
        }
        Ok(())
    }
}

/// Start capturing, on this thread, the inputs of the `Op::Attention` of layer `layer` (of
/// `n_layer`, numbered by the order in which the ops first name their K cache tensors) that has
/// more than one query row and attends over at least `kv_len` keys; the last such op is kept (a
/// prompt's last prefill chunk, for `kv_len` its length). A diagnosis knob for the flash-prefill
/// capture test: copying a deep KV cache costs memory and time, so nothing is copied unless a test
/// starts it. Drops any capture started before. Tensor ids are local to each graph: the layer
/// numbering assumes every graph declares its K caches at the same ids, and a run where they
/// differ is refused by [`take_attention_capture`], not renumbered.
#[cfg(feature = "facap")]
pub fn start_attention_capture(n_layer: usize, layer: usize, kv_len: usize) {
    assert!(layer < n_layer, "layer {layer} of {n_layer}");
    ATTN.with(|a| {
        *a.borrow_mut() = Some(AttnTap {
            n_layer,
            layer,
            kv_len,
            k_caches: Vec::new(),
            seen: 0,
            refusal: None,
            found: None,
        });
    });
}

/// Stop the attention capture and return the last op it matched, if any. An error when an op it
/// wanted has something the capture does not model, or the ops that ran do not name exactly the
/// model's layers in whole passes.
#[cfg(feature = "facap")]
pub fn take_attention_capture() -> Result<Option<AttnCapture>, String> {
    let Some(mut tap) = ATTN.with(|a| a.borrow_mut().take()) else {
        return Ok(None);
    };
    tap.check()?;
    Ok(tap.found.take())
}

/// Whether the `Op::Attention` about to run is the one the capture wants (counting it as seen).
#[cfg(feature = "facap")]
pub(crate) fn attention_wanted(
    rows: usize,
    kv_len: usize,
    k_cache: u32,
    unsupported: Option<&str>,
) -> bool {
    ATTN.with(|a| {
        a.borrow_mut()
            .as_mut()
            .is_some_and(|t| t.wanted(rows, kv_len, k_cache, unsupported))
    })
}

#[cfg(feature = "facap")]
pub(crate) fn capture_attention(c: AttnCapture) {
    ATTN.with(|a| {
        if let Some(t) = a.borrow_mut().as_mut() {
            t.found = Some(c);
        }
    });
}

#[cfg(all(test, feature = "facap"))]
mod facap_tests {
    use super::*;

    fn tap(n_layer: usize, layer: usize, kv_len: usize) -> AttnTap {
        AttnTap {
            n_layer,
            layer,
            kv_len,
            k_caches: Vec::new(),
            seen: 0,
            refusal: None,
            found: None,
        }
    }

    /// Runs `passes` passes of `n_layer` layers, K cache ids `10 + layer`, and returns which ops
    /// the tap wanted.
    fn run(t: &mut AttnTap, passes: usize, rows: usize, kv_len: usize) -> Vec<bool> {
        (0..passes * t.n_layer)
            .map(|i| t.wanted(rows, kv_len, 10 + (i % t.n_layer) as u32, None))
            .collect()
    }

    /// The wanted op is the layer's K cache, in each pass, with several rows and a deep enough
    /// cache.
    #[test]
    fn the_tap_wants_one_layer_of_each_pass_with_several_rows() {
        let mut t = tap(3, 1, 100);
        assert_eq!(
            run(&mut t, 2, 8, 100),
            [false, true, false, false, true, false]
        );
        assert!(
            !tap(3, 0, 100).wanted(1, 100, 10, None),
            "a decode row is not wanted"
        );
        assert!(
            !tap(3, 0, 100).wanted(8, 99, 10, None),
            "a shallow cache is not wanted"
        );
    }

    /// Layers are numbered by their K cache, not by position in the stream: a chunk that visits
    /// them in a different order is not mistaken for a layer shift, and a layer seen late is the
    /// same one.
    #[test]
    fn a_layer_is_its_k_cache_not_its_place_in_the_stream() {
        let mut t = tap(3, 2, 100);
        for k in [10, 11, 12] {
            t.wanted(8, 100, k, None);
        }
        assert!(t.wanted(8, 100, 12, None), "layer 2 again");
        assert!(!t.wanted(8, 100, 10, None));
    }

    /// A count that is not whole passes, or names more caches than layers, is refused: red here
    /// is the guard working.
    #[test]
    fn a_count_that_is_not_whole_passes_is_refused() {
        let mut t = tap(3, 1, 100);
        run(&mut t, 2, 8, 100);
        assert!(t.check().is_ok());
        t.wanted(8, 100, 10, None);
        let e = t.check().unwrap_err();
        assert!(e.contains("7 attention ops"), "{e}");
        let mut t = tap(3, 1, 100);
        for k in [10, 11, 12, 13] {
            t.wanted(8, 100, k, None);
        }
        let e = t.check().unwrap_err();
        assert!(e.contains("4 distinct K caches"), "{e}");
    }

    /// A wanted op with sinks, a mask or the like is refused, and one that is not wanted is not.
    #[test]
    fn an_unmodelled_wanted_op_is_refused() {
        let mut t = tap(2, 0, 100);
        assert!(!t.wanted(8, 100, 10, Some("a sliding-window mask")));
        assert!(!t.wanted(1, 100, 11, Some("sinks")));
        let e = t.check().unwrap_err();
        assert!(e.contains("sliding-window mask"), "{e}");
        let mut t = tap(2, 0, 100);
        assert!(t.wanted(8, 100, 10, None));
        assert!(!t.wanted(8, 100, 11, Some("sinks")));
        assert!(
            t.check().is_ok(),
            "layer 1's sinks are not the wanted layer's"
        );
    }
}
