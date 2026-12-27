//! What `infr bench` gives a model: the context it opens, and the tokens it feeds,
//! `llama-bench`'s random ids or real text.

use anyhow::{Result, anyhow};

use super::SeamModel;

/// The multiple `infr bench` rounds its Vulkan context up to. `llama-bench` measures in a context
/// padded to it (`GGML_PAD` of `n_ctx` in `llama-context.cpp`), and the coopmat attention kernels
/// read whole key tiles, the largest of which is this many rows: they are picked only where that
/// read fits the cache, so an unpadded context runs a chunk that ends off the tile grid on the
/// split-K kernels past 512 keys, and on the scalar `attn_kv` up to there.
const BENCH_CTX_PAD: usize = 256;

/// The context a bench cell of `want` tokens opens under a context limit of `limit`: `want`
/// rounded up to [`BENCH_CTX_PAD`], no further than `limit`, and never below `want`.
fn bench_ctx_rows(want: usize, limit: usize) -> usize {
    want.next_multiple_of(BENCH_CTX_PAD).min(limit).max(want)
}

impl SeamModel {
    /// The context `infr bench` opens on Vulkan for a cell that needs `want` tokens: `want`
    /// padded for the attention kernels' tile reads, the padding going no further than `--ctx`,
    /// or the trained context without one.
    pub fn bench_ctx(&self, want: usize) -> usize {
        bench_ctx_rows(want, crate::seam::one_shot_ctx(&self.cfg, &self.ecfg))
    }
}

/// The text `infr bench --workload text` feeds when no file is named: the frozen deep-context
/// prompt of the GPU tolerance gate (`docs/testing/gpu-tolerance.md`, "The prompt"), files of this
/// repository joined in a fixed order. Real prose and code with no repetition, as a coding
/// agent's context is, and frozen, so a figure measured on it stays comparable with a later one.
pub const BENCH_TEXT_BUILTIN: &str = include_str!("../../../tests/fixtures/deep_context.txt");

/// What one `infr bench` run feeds the model at every step it times or warms: the prefill, the
/// depth fill, and the decode.
///
/// The ids matter on a routed-expert model, where they choose the experts each token runs
/// through: a decode fed its own tokens and one fed random ids are different loads, and only the
/// second is what `llama-bench` measures.
#[derive(Clone, Debug)]
pub enum BenchWorkload {
    /// `llama-bench`'s workload: the prefill, the depth fill and every decode step feed ids from
    /// one seeded random stream (`bench_prompt_ids`), so no step's input depends on the
    /// model's output. A depth fill is a prefix of the prompt after it, and a decode feeds the
    /// stream's continuation.
    LlamaBench,
    /// A real-text workload: the prefill and the depth fill feed the text's tokens, from its
    /// start, and the decode feeds the model's own greedy tokens. Never repeated: a run that needs
    /// more tokens than the text holds is refused.
    Text {
        /// What the run is reported as ([`BenchWorkload::label`]).
        label: String,
        /// The text's token ids.
        ids: Vec<u32>,
    },
}

impl BenchWorkload {
    /// The name every bench result is reported under, so no figure is read without knowing
    /// which workload produced it.
    pub fn label(&self) -> &str {
        match self {
            Self::LlamaBench => "llama-bench",
            Self::Text { label, .. } => label,
        }
    }

    /// The `n` ids a prompt of `n` tokens feeds, for a model of `vocab` token ids. A shorter
    /// prompt is a prefix of a longer one, which the depth fill relies on: the timed run then
    /// prefills only the suffix after it.
    pub(crate) fn prompt(&self, n: usize, vocab: usize) -> Result<Vec<u32>> {
        match self {
            Self::LlamaBench => Ok(super::bench_prompt_ids(n, vocab)),
            Self::Text { label, ids } => ids.get(..n).map(<[u32]>::to_vec).ok_or_else(|| {
                anyhow!(
                    "the bench text ({label}) is {} tokens, fewer than the {n} one prompt of this \
                     run feeds (a warmup, a depth fill, or the timed prompt with the token the \
                     decode starts from); a text is never repeated, so give a longer one or ask \
                     for a shorter prompt or depth",
                    ids.len()
                )
            }),
        }
    }

    /// The request a decode of `n_gen` tokens after a `prompt_len`-token prompt runs under:
    /// `llama-bench`'s feeds the random stream's next `n_gen - 1` ids (the decode's first step
    /// feeds the prompt's last token)
    /// ([`RequestCtx::with_decode_feed`](crate::sampling::RequestCtx::with_decode_feed)); a
    /// text workload's decode feeds what it samples, so it runs under none.
    pub(crate) fn decode_req(
        &self,
        prompt_len: usize,
        n_gen: usize,
        vocab: usize,
    ) -> Option<crate::sampling::RequestCtx> {
        match self {
            Self::LlamaBench if n_gen > 0 => {
                let mut ids = super::bench_prompt_ids(prompt_len + n_gen - 1, vocab);
                let feed = ids.split_off(prompt_len);
                Some(crate::sampling::RequestCtx::new(Default::default()).with_decode_feed(feed))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BenchWorkload;
    use super::bench_ctx_rows;

    /// `llama-bench`'s decode feeds the random stream's continuation past the prompt, whatever
    /// the prompt's length, so a decode's inputs are fixed before the model runs.
    #[test]
    fn the_llama_bench_decode_feeds_the_stream_past_the_prompt() {
        let vocab = 151_936;
        let w = BenchWorkload::LlamaBench;
        let stream = super::super::bench_prompt_ids(1024 + 64, vocab);
        for prompt_len in [1, 17, 1024] {
            assert_eq!(w.prompt(prompt_len, vocab).unwrap(), stream[..prompt_len]);
            let req = w.decode_req(prompt_len, 64, vocab).expect("a fed decode");
            assert_eq!(
                req.decode_feed().unwrap(),
                &stream[prompt_len..prompt_len + 63],
                "prompt {prompt_len}"
            );
        }
        assert!(w.decode_req(16, 0, vocab).is_none(), "no decode, no feed");
    }

    /// A text workload feeds the text's own tokens from its start, decodes what it samples, and
    /// refuses a prompt longer than the text rather than repeating it.
    #[test]
    fn a_text_workload_feeds_its_tokens_and_refuses_to_repeat_them() {
        let ids: Vec<u32> = (100..140).collect();
        let w = BenchWorkload::Text {
            label: "text:t.txt".to_string(),
            ids: ids.clone(),
        };
        assert_eq!(w.label(), "text:t.txt");
        assert_eq!(w.prompt(40, 1000).unwrap(), ids);
        assert_eq!(w.prompt(7, 1000).unwrap(), ids[..7]);
        assert!(
            w.decode_req(7, 64, 1000).is_none(),
            "the decode feeds its own tokens"
        );
        let err = w.prompt(41, 1000).unwrap_err().to_string();
        assert!(err.contains("is 40 tokens, fewer than the 41"), "{err}");
    }

    /// A context limit far past every cell below.
    const TRAINED: usize = 40_960;

    #[test]
    fn the_bench_context_covers_the_tile_read_at_the_cell_s_end() {
        // infr-vulkan's `NONFA_KV_TILE`, the longest tile of keys a kernel reads whole.
        const NONFA_KV_TILE: usize = 256;
        for end in [544usize, 992, 4128] {
            // What `bench_vulkan` asks for: the cell's end and its headroom.
            let rows = bench_ctx_rows(end + 16, TRAINED);
            assert!(
                rows >= end.next_multiple_of(NONFA_KV_TILE),
                "a cell ending at {end} got {rows} rows"
            );
        }
    }

    #[test]
    fn a_context_limit_stops_the_padding_and_never_cuts_the_cell() {
        assert_eq!(bench_ctx_rows(560, TRAINED), 768);
        assert_eq!(bench_ctx_rows(768, TRAINED), 768);
        assert_eq!(bench_ctx_rows(560, 700), 700, "padded up to the limit only");
        assert_eq!(bench_ctx_rows(560, 512), 560, "a cell past the limit stays");
    }
}
