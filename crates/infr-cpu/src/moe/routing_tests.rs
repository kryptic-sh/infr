use super::*;

#[test]
fn selection_scores_guards_degenerate_expert_group_counts() {
    // Empty probs or non-divisible n_expert_groups must not panic or divide by zero.
    assert!(selection_scores(&[], None, 4, 2).is_empty());
    let probs = [0.5f32, 0.3, 0.2];
    assert_eq!(selection_scores(&probs, None, 2, 1), probs);
    assert_eq!(selection_scores(&probs, None, 8, 2), probs);
}
