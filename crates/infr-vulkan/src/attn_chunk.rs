//! The split-K chunk plan of decode attention: how many keys one `(head, chunk)` workgroup scans.
//!
//! Two call paths record decode attention, and they must cut a span the same way, because a
//! chunk boundary is a point where the online-softmax partials are merged and moving one changes
//! the result's last bits:
//!
//! - the STATIC path (`INFR_SEAM_REPLAY=0`, and every batched forward) pushes the chunk as a
//!   constant: [`static_chunk`];
//! - the record-once REPLAY path bakes a floor from the cache's capacity ([`baked_min_chunk`])
//!   and lets `attn_live.comp`, `attn_decode.comp` and `attn_partial.comp` (SELF_CHUNK) derive
//!   the chunk from the live key count each token. The tests here hold a host copy of that
//!   expression against the shaders' text and against [`static_chunk`].
//!
//! How a chunk's key range is indexed is the kernels' own arithmetic, with no host copy to test
//! here. That every live key is scanned exactly once is held on a device, against a host
//! attention, by `tests/attn_split_host.rs`, an ignored test, and only for full-causal spans (no
//! window, no canvas) up to its largest case. Windowed and ring spans are held to a host
//! reference by `attn_decode_builds_match_their_emulation`
//! (`kernel_precision/attention/decode.rs`, ignored too); nothing host-referenced covers a canvas
//! span.
//!
//! The floor is the tuning parameter `attn_split.decode_min_chunk`. An MTP verify batch scores
//! the positions a decode step would, so it takes the decode floor too (`uses_decode_floor`).

use infr_core::tier::{self, AttnSplitCfg};

use crate::adapter::{ATTN_MAX_CHUNKS, ATTN_SPLIT};

/// The default of `attn_split.decode_min_chunk` on a discrete device in the slow class, the class
/// PR 105 measured it on (`docs/perf/vulkan-decode.md`, "Decode attention split-K chunk floor").
pub const SLOW_CLASS_DECODE_MIN_CHUNK: usize = 16;

/// The default of `attn_split.decode_min_chunk` everywhere else: the floor of the prefill rows'
/// policy, which every device's decode ran before PR 105.
pub const DECODE_MIN_CHUNK: usize = ATTN_SPLIT.min_chunk;

/// `attn_decode.comp` stages one chunk's scores per head in `shared float sc[GQA_G * SC_MAX]`
/// (`SC_MAX = 512u`, keeping LDS at 2.75 KB for 16-wave occupancy on RDNA3 and under 16 KB at
/// `GQA_G = 4`). Both the static decode policy (`decode_split`) and the replay shaders'
/// `SELF_CHUNK` ceiling pin here, while prefill split-K keeps `ATTN_PARTIAL_MAX_CHUNK` (1024).
pub const ATTN_DECODE_MAX_CHUNK: usize = 512;

/// Decode's split policy at the floor `min_chunk`: [`ATTN_SPLIT`]'s shape with that floor and
/// [`ATTN_DECODE_MAX_CHUNK`] as its ceiling.
fn decode_split(min_chunk: usize) -> AttnSplitCfg {
    AttnSplitCfg {
        min_chunk,
        max_chunk: ATTN_DECODE_MAX_CHUNK,
        ..ATTN_SPLIT
    }
}

/// Whether a static attention of `rows` query rows is cut with the decode floor: a decode row,
/// and an MTP verify batch, whose rows must match the decode rows at the same positions.
pub fn uses_decode_floor(rows: usize, mtp_verify: bool) -> bool {
    rows == 1 || mtp_verify
}

/// The chunk the static path records for `span` keys at the decode floor `min_chunk`.
pub fn static_chunk(span: usize, min_chunk: usize) -> usize {
    tier::adaptive_chunk(span, &decode_split(min_chunk))
}

/// The floor a record-once replay bakes for a cache of `cap_rows` rows: `min_chunk`, raised only
/// when the capacity would otherwise need more chunks than the combine can index.
pub fn baked_min_chunk(cap_rows: usize, min_chunk: usize) -> usize {
    tier::baked_chunk(cap_rows, ATTN_MAX_CHUNKS, min_chunk)
}

/// The most chunks `attn_live.comp` can count for a recording of `n_chunks` chunks of at least
/// `chunk` keys: its chunk is a 32nd of the span, from `chunk` up to [`ATTN_DECODE_MAX_CHUNK`]
/// keys, so a short span never gives 64, and a long one gives chunks of that ceiling or `chunk`.
pub fn live_chunk_bound(chunk: usize, n_chunks: usize) -> usize {
    let long = (n_chunks * chunk).div_ceil(chunk.max(ATTN_DECODE_MAX_CHUNK));
    n_chunks.min(long.max(63))
}

/// The chunks a replayed decode lays its partials out in: the head stride of `pm`, `pl` and `pacc`,
/// which sizes those buffers and is what both shader passes address them by. `packed`
/// (`attn_split.combine_fast`) takes the most the prologue can count, else the whole recorded
/// capacity. It depends on nothing that moves between tokens, so a recording keeps one layout.
pub fn replay_stride(packed: bool, chunk: usize, n_chunks: usize) -> usize {
    if packed {
        live_chunk_bound(chunk, n_chunks)
    } else {
        n_chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both defaults of the floor.
    const FLOORS: [usize; 2] = [SLOW_CLASS_DECODE_MIN_CHUNK, DECODE_MIN_CHUNK];

    /// What the replay shaders compute per token from the baked floor and the live span.
    fn live_chunk(baked: usize, span: usize) -> usize {
        // The replay shaders' adaptive ceiling matches `attn_decode.comp`'s `SC_MAX` (512), so
        // replay cuts a span like `static_chunk` at every depth without overflowing `sc[]`.
        baked.max((span / 32).clamp(1, ATTN_DECODE_MAX_CHUNK))
    }

    #[test]
    fn the_live_chunk_bound_covers_every_span_a_recording_allows() {
        for chunk in [1usize, 16, 64, 100, 128, 512, 1000, 4096] {
            for n_chunks in [1usize, 2, 33, 63, 64, 100, 1024] {
                let cap = chunk * n_chunks;
                if cap > 1 << 21 {
                    continue;
                }
                let count = |span: usize| span.div_ceil(live_chunk(chunk, span));
                let most = (1..=cap).map(count).max().unwrap();
                let bound = live_chunk_bound(chunk, n_chunks);
                assert!(
                    most <= bound,
                    "chunk {chunk} x {n_chunks}: {most} > {bound}"
                );
                // No looser than the short spans' count, so that a recording is not refused
                // for chunks it cannot count.
                assert!(
                    bound <= most.max(63),
                    "chunk {chunk} x {n_chunks}: {bound} > {most}"
                );
            }
        }
    }

    /// The plan, as literals. A change of the floor, of the target chunk count or of the ceiling
    /// has to face these.
    #[test]
    fn the_plan_is_pinned_at_both_floors() {
        assert_eq!(FLOORS, [16, 64]);
        // (span, chunk at floor 16, chunk at floor 64)
        for (span, at16, at64) in [
            (1usize, 16usize, 64usize),
            (17, 16, 64),
            (100, 16, 64),
            (511, 16, 64),
            (512, 16, 64),
            (544, 17, 64),
            (1024, 32, 64),
            (2047, 63, 64),
            (2048, 64, 64),
            (2080, 65, 65),
            (4096, 128, 128),
            (16384, 512, 512),
            // Past 16k decode pins to `ATTN_DECODE_MAX_CHUNK` (512, matching `attn_decode.comp`'s
            // `SC_MAX`) so `sc[GQA_G * 512]` never overflows; prefill split-K keeps growing to 1024.
            (16416, 512, 512),
            (32000, 512, 512),
            (32768, 512, 512),
            (1 << 20, 512, 512),
        ] {
            assert_eq!(static_chunk(span, 16), at16, "span {span}, floor 16");
            assert_eq!(static_chunk(span, 64), at64, "span {span}, floor 64");
        }
        // Prefill short-turn split-K keeps growing past 16k up to `ATTN_PARTIAL_MAX_CHUNK` (1024).
        assert_eq!(tier::adaptive_chunk(32000, &ATTN_SPLIT), 1000);
        assert_eq!(
            tier::adaptive_chunk(32768, &ATTN_SPLIT),
            crate::adapter::ATTN_PARTIAL_MAX_CHUNK
        );
        // The two floors differ exactly below 32 chunks of 64 keys: PR 105's claim that only
        // spans under 512 changed was off by this much.
        for span in 1..=4096 {
            assert_eq!(
                static_chunk(span, 16) != static_chunk(span, 64),
                span < 2048,
                "span {span}"
            );
        }
        // Up to the decode ceiling (16k), the 64-key decode floor matches the prefill rows' policy;
        // above it decode pins at `ATTN_DECODE_MAX_CHUNK` while prefill keeps growing to 1024.
        let decode_knee = ATTN_DECODE_MAX_CHUNK * ATTN_SPLIT.target_chunks;
        for span in (1..=decode_knee).step_by(61) {
            assert_eq!(
                static_chunk(span, ATTN_SPLIT.min_chunk),
                tier::adaptive_chunk(span, &ATTN_SPLIT),
                "span {span}"
            );
        }
    }

    /// The replay path's per-token chunk equals the static path's wherever the cache's capacity
    /// leaves the baked floor at the tuned one, so the two paths cut a span identically. Past
    /// that capacity the baked floor rises cleanly while staying within `ATTN_DECODE_MAX_CHUNK` up
    /// to `ATTN_DECODE_MAX_CHUNK * ATTN_MAX_CHUNKS` rows.
    #[test]
    fn replay_cuts_a_span_like_the_static_path() {
        let decode_cap_limit = ATTN_DECODE_MAX_CHUNK * ATTN_MAX_CHUNKS;
        for floor in FLOORS {
            let largest_unraised = floor * ATTN_MAX_CHUNKS;
            for cap_rows in [1, 4096, 32768, largest_unraised]
                .into_iter()
                .filter(|&c| c <= largest_unraised)
            {
                let baked = baked_min_chunk(cap_rows, floor);
                assert_eq!(baked, floor, "floor {floor}, capacity {cap_rows}");
                for span in (1..=cap_rows).step_by(7) {
                    let live = live_chunk(baked, span);
                    assert_eq!(
                        live,
                        static_chunk(span, floor),
                        "floor {floor}, capacity {cap_rows}, span {span}"
                    );
                    assert!(
                        live <= ATTN_DECODE_MAX_CHUNK,
                        "floor {floor}, capacity {cap_rows}, span {span}: live {live} > {ATTN_DECODE_MAX_CHUNK}"
                    );
                }
            }
            let raised = baked_min_chunk(largest_unraised + 1, floor);
            assert_eq!(raised, floor + 1, "floor {floor}");
            assert_eq!(live_chunk(raised, 1), floor + 1);
            assert!(tier::n_chunks(largest_unraised + 1, raised) <= ATTN_MAX_CHUNKS);
            // Raised capacities strictly above `largest_unraised` up to
            // `ATTN_DECODE_MAX_CHUNK * ATTN_MAX_CHUNKS` raise `baked` cleanly above `floor` and
            // never exceed `ATTN_DECODE_MAX_CHUNK` (512).
            for cap_rows in [
                largest_unraised + 1,
                32768,
                131_072,
                262_144,
                decode_cap_limit,
            ]
            .into_iter()
            .filter(|&c| c > largest_unraised)
            {
                let baked = baked_min_chunk(cap_rows, floor);
                assert!(
                    baked > floor && baked <= ATTN_DECODE_MAX_CHUNK,
                    "floor {floor}, capacity {cap_rows}: baked {baked} outside ({floor}, {ATTN_DECODE_MAX_CHUNK}]"
                );
                assert!(tier::n_chunks(cap_rows, baked) <= ATTN_MAX_CHUNKS);
                for span in [1, 16384, 16416, 32768, cap_rows]
                    .into_iter()
                    .filter(|&s| s <= cap_rows)
                {
                    let live = live_chunk(baked, span);
                    assert_eq!(
                        live,
                        baked.max(static_chunk(span, floor)),
                        "floor {floor}, capacity {cap_rows}, span {span}"
                    );
                    assert!(
                        live <= ATTN_DECODE_MAX_CHUNK,
                        "floor {floor}, capacity {cap_rows}, span {span}: live {live} > {ATTN_DECODE_MAX_CHUNK}"
                    );
                }
            }
            // One row past `ATTN_DECODE_MAX_CHUNK * ATTN_MAX_CHUNKS`, `baked` exceeds 512 so the
            // host gate routes replay to `attn_partial_dynac_bda` (which stages `sc[1024]`).
            assert_eq!(
                baked_min_chunk(decode_cap_limit + 1, floor),
                ATTN_DECODE_MAX_CHUNK + 1,
                "floor {floor}"
            );
        }
    }

    /// `live_chunk` above is a copy of what the three replay kernels evaluate; this holds the copy
    /// to their text, and pins `attn_decode.comp`'s `SC_MAX` slab to the same ceiling so the two
    /// can never drift apart again.
    #[test]
    fn the_replay_kernels_spell_the_same_policy() {
        // Prefill's host policy ceiling is `attn_partial.comp`'s stage bound (1024), while decode
        // and the three replay kernels' `SELF_CHUNK` ceiling pin to `ATTN_DECODE_MAX_CHUNK` (512).
        assert_eq!(
            (ATTN_SPLIT.target_chunks, ATTN_SPLIT.max_chunk),
            (32, crate::adapter::ATTN_PARTIAL_MAX_CHUNK)
        );
        assert_eq!(
            (
                decode_split(DECODE_MIN_CHUNK).target_chunks,
                decode_split(DECODE_MIN_CHUNK).max_chunk
            ),
            (32, ATTN_DECODE_MAX_CHUNK)
        );
        let decode_src = include_str!("../shaders/attn_decode.comp");
        let want_sc = format!("#define SC_MAX {ATTN_DECODE_MAX_CHUNK}u");
        assert!(
            decode_src.contains(&want_sc),
            "attn_decode.comp no longer declares `{want_sc}`"
        );
        assert!(
            decode_src.contains("shared float sc[GQA_G * SC_MAX];"),
            "attn_decode.comp's sc[] is no longer sized by SC_MAX"
        );
        for (name, src, floor) in [
            (
                "attn_live.comp",
                include_str!("../shaders/attn_live.comp"),
                "pc.min_chunk",
            ),
            ("attn_decode.comp", decode_src, "pc.chunk"),
            (
                "attn_partial.comp",
                include_str!("../shaders/attn_partial.comp"),
                "pc.chunk",
            ),
        ] {
            let want = format!(
                "uint chunkv = max({floor}, min(max(span / 32u, 1u), {ATTN_DECODE_MAX_CHUNK}u));"
            );
            assert!(src.contains(&want), "{name} no longer computes `{want}`");
        }
    }

    #[test]
    fn an_mtp_verify_batch_takes_the_decode_floor() {
        assert!(uses_decode_floor(1, false));
        assert!(uses_decode_floor(1, true));
        assert!(uses_decode_floor(7, true));
        assert!(!uses_decode_floor(7, false));
    }

    /// The packed stride holds every live count of a recording, however far its span grows, and
    /// never exceeds the capacity the caller may have sized its buffers by.
    #[test]
    fn the_packed_stride_holds_every_live_count_and_fits_the_capacity() {
        for chunk in [1usize, 16, 64, 512] {
            for n_chunks in [1usize, 33, 63, 64, 100, 513, 1024] {
                let stride = replay_stride(true, chunk, n_chunks);
                assert!(stride <= n_chunks, "chunk {chunk} x {n_chunks}");
                for span in 1..=(chunk * n_chunks).min(1 << 17) {
                    let live = span.div_ceil(live_chunk(chunk, span));
                    assert!(live <= stride, "chunk {chunk} x {n_chunks}, span {span}");
                }
                assert_eq!(replay_stride(false, chunk, n_chunks), n_chunks);
            }
        }
        // It packs where it matters: a 32k cache at the slow class's floor, 65 chunks for 513.
        assert_eq!(replay_stride(true, 64, 513), 65);
    }
}
