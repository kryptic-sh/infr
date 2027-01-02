//! The resident weights' pre-load price, through each function that prices a load.

use super::*;

/// Arena blocks small enough for a synthetic model to leave their tails empty.
const COST: infr_vulkan::WeightLoadCost = infr_vulkan::WeightLoadCost {
    align: 256,
    block_min: 1 << 20,
    staging: 0,
};

/// Three weights of more than half a block each, so no two share one.
const ROWS: [&str; 3] = [
    "blk.0.ssm_out.weight",
    "blk.1.ssm_out.weight",
    "blk.2.ssm_out.weight",
];
const SHAPE: [usize; 2] = [64, 2560];

/// What the arena commits for [`ROWS`]: a block each. The floor and its overhead share are less,
/// so only a price that replays the placement reaches it.
const COMMITTED: u64 = 3 << 20;

fn config() -> Config {
    Config {
        n_layer: 3,
        ..Default::default()
    }
}

fn tensors() -> Vec<infr_core::TensorInfo> {
    ROWS.iter()
        .map(|&name| infr_core::TensorInfo {
            name: name.into(),
            shape: SHAPE.to_vec(),
            dtype: DType::F32,
            offset: 0,
            nbytes: SHAPE.iter().product::<usize>() * 4,
        })
        .collect()
}

#[test]
fn a_resident_load_is_held_for_the_blocks_the_arena_commits() {
    let (weights, _) = super::resident_load_held_for(
        &tensors(),
        false,
        &config(),
        &EngineConfig::default(),
        false,
        infr_core::Exl3Weights::Refused,
        true,
        false,
        |_, _, _, _| false,
        COST,
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        0,
    );
    assert_eq!(weights, COMMITTED);
}

#[test]
fn a_streamed_load_is_held_for_the_blocks_its_resident_half_commits() {
    let (weights, _) = super::dense_stream_resident_held_for(
        &tensors(),
        false,
        &config(),
        &EngineConfig::default(),
        false,
        infr_core::Exl3Weights::Refused,
        true,
        false,
        |_, _, _, _| false,
        COST,
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        0,
        &[],
    );
    assert_eq!(weights, COMMITTED);
}

#[test]
fn a_paged_load_is_held_for_the_blocks_its_resident_half_commits() {
    use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf, TensorSpec};
    let model = SyntheticModel {
        meta: vec![],
        tensors: ROWS
            .iter()
            .map(|&name| TensorSpec::new(name, SHAPE.to_vec(), Fill::Rand(0.1)))
            .collect(),
    };
    let file = TempGguf::write("paged-load-price", &model);
    let g = Gguf::open(file.path()).expect("open the synthetic gguf");
    let (weights, _) = super::moe_resident_load_held_for(
        &g,
        &config(),
        &EngineConfig::default(),
        false,
        infr_core::Exl3Weights::Refused,
        true,
        |_, _, _, _| false,
        COST,
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        0,
    );
    assert_eq!(weights, COMMITTED);
}
