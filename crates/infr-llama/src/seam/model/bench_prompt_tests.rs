use super::bench_prompt_ids;

/// The prompt is reproducible, prefix-stable (the depth warm relies on it), in range, and
/// spread over the vocabulary rather than confined to a short run of ids.
#[test]
fn bench_prompt_spans_the_vocabulary() {
    let vocab = 151_936;
    let ids = bench_prompt_ids(2048, vocab);
    assert_eq!(ids.len(), 2048);
    assert_eq!(ids, bench_prompt_ids(2048, vocab));
    assert_eq!(ids[..512], bench_prompt_ids(512, vocab)[..]);
    assert!(ids.iter().all(|&t| (t as usize) < vocab));
    let distinct: std::collections::BTreeSet<u32> = ids.iter().copied().collect();
    assert!(
        distinct.len() > 1900,
        "{} distinct ids of 2048",
        distinct.len()
    );
    // Every eighth of the vocabulary gets a share.
    for b in 0..8 {
        let lo = vocab * b / 8;
        let hi = vocab * (b + 1) / 8;
        let k = ids
            .iter()
            .filter(|&&t| (lo..hi).contains(&(t as usize)))
            .count();
        assert!(k > 128, "ids in [{lo}, {hi}): {k} of 2048");
    }
    // A vocabulary smaller than the prompt still stays in range.
    assert!(bench_prompt_ids(64, 3).iter().all(|&t| t < 3));
}

/// The first ids are the figures every recorded bench was run on: the stream is a bench's
/// input, so a generator change that moved it would move every MoE figure with it. Two
/// vocabularies, neither a power of two, so the `% vocab` reduction is exercised.
#[test]
fn bench_prompt_first_ids_are_pinned() {
    assert_eq!(
        bench_prompt_ids(8, 151_936),
        [16144, 127726, 150428, 13975, 60644, 55111, 35355, 137425]
    );
    assert_eq!(
        bench_prompt_ids(8, 32_003),
        [15267, 4255, 24343, 19500, 4546, 18891, 13888, 27382]
    );
}
