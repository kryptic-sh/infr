# The Hadamard emulation test expects the shuffle builds on every device

2026-12-26.

`Had::stem` (`crates/infr-vulkan/src/kernel_precision/exl3/hadamard.rs`) names
`hadamard_s512` and `hadamard_s1024` for blocks 512 and 1024.
`Recorder::hadamard_build` takes them only on a device with subgroup shuffle
whose limits admit the build, and the wide `hadamard` build otherwise. On a
device without them, `hadamard_matches_its_emulation` fails on the dispatched
kernel's name although the fallback is right. Found by reading; every card it
has run on here has the feature.

What it would take: name the build the device picks, by the rule
`takes_shuffle_build` in `recorder/recorder_tests/embed.rs` already holds
`hadamard_build` to, and score the wide build's order there. Show it by turning
`subgroup_shuffle` off on a test backend, as
`the_wide_hadamard_fallback_is_the_shuffle_build_bit_for_bit` does.
