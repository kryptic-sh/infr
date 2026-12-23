//! The did-you-mean suggestion for a mistyped config path.

use super::Config;

/// The closest known config path to `typo`, for a did-you-mean suggestion. `None` when nothing is
/// close enough to be worth guessing.
pub(super) fn suggest_path(typo: &str) -> Option<String> {
    let paths = Config::all_paths();
    let mut best: Option<(usize, String)> = None;
    for p in paths {
        let d = edit_distance(typo, &p);
        if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, p));
        }
    }
    // The budget grows with the typed length and has a floor: enough for a transposed pair or a
    // dropped segment character, not enough to suggest an unrelated knob.
    let budget = (typo.len() / 3).max(2);
    best.filter(|(d, _)| *d <= budget).map(|(_, p)| p)
}

/// Plain Levenshtein distance over bytes (paths are ASCII).
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let sub = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
            cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}
