//! The attention cases: what each runs, the parameters it pins and the kernel it must dispatch.

use super::*;

/// What a case dispatches through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// `Op::Attention` through the adapter.
    Attention,
    /// `Op::Mla` through the adapter; `sg` pins the subgroup tier, `ff` passes YaRN frequency
    /// divisors, and `bias` passes an additive `[rows, kv_len]` score bias.
    Mla { sg: bool, ff: bool, bias: bool },
    /// `Recorder::attention` (`attn.comp`), which no graph op reaches.
    Online,
    /// `Recorder::mla_flash_576_512` (`attn_flash_own_bm16_hd576_512`): unequal K/V widths
    /// (576/512, value stride 576, MQA `nh` heads over 1 KV head).
    MlaFlash,
}

/// One attention op to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AttnCase {
    pub(super) family: &'static str,
    pub(super) kind: Kind,
    /// Query rows, the last at position `kv - 1`.
    pub(super) rows: usize,
    /// Keys in the cache.
    pub(super) kv: usize,
    pub(super) nh: usize,
    pub(super) nkv: usize,
    pub(super) hd: usize,
    /// The kernel the case must dispatch.
    pub(super) stem: &'static str,
    /// Cooperative matrices masked off for the run.
    pub(super) no_coopmat: bool,
    /// Runs on [`ramp_inputs`], whose running max moves inside many half blocks, in place of
    /// [`attn_inputs`].
    pub(super) ramp: bool,
    /// Tuning parameters pinned for the run.
    pub(super) tune: &'static [(&'static str, &'static str)],
}

impl AttnCase {
    pub(super) fn label(&self) -> String {
        match self.kind {
            Kind::Mla { sg, ff, bias } => format!(
                "mla{}{}{} rows={} kv={} nh={}",
                if sg { "_sg" } else { "" },
                if ff { "_ff" } else { "" },
                if bias { "_bias" } else { "" },
                self.rows,
                self.kv,
                self.nh
            ),
            Kind::MlaFlash => format!(
                "mla_flash rows={} kv={} nh={} hd=576/512{}",
                self.rows,
                self.kv,
                self.nh,
                if self.ramp { " ramp" } else { "" }
            ),
            _ => format!(
                "rows={} kv={} nh={} nkv={} hd={}{}",
                self.rows,
                self.kv,
                self.nh,
                self.nkv,
                self.hd,
                if self.ramp { " ramp" } else { "" }
            ),
        }
    }

    /// The query row's absolute position.
    pub(super) const fn hd_k(&self) -> usize {
        match self.kind {
            Kind::MlaFlash => crate::recorder::MLA_FLASH_HD_K as usize,
            _ => self.hd,
        }
    }

    pub(super) const fn mla_flash(
        rows: usize,
        kv: usize,
        nh: usize,
        tune: &'static [(&'static str, &'static str)],
    ) -> Self {
        Self {
            family: "attn_flash",
            kind: Kind::MlaFlash,
            rows,
            kv,
            nh,
            nkv: 1,
            hd: crate::recorder::MLA_FLASH_HD_V as usize,
            stem: "attn_flash_own_bm16_hd576_512",
            no_coopmat: false,
            ramp: false,
            tune,
        }
    }

    pub(super) fn pos(&self) -> usize {
        self.kv - self.rows
    }

    /// The flash split count the case pins (`attn_flash.splits`), or 1.
    pub(super) fn splits(&self) -> usize {
        self.tune
            .iter()
            .find(|(k, _)| *k == "attn_flash.splits")
            .map_or(1, |(_, v)| v.parse().expect("a split count"))
    }

    pub(super) const fn attention(
        family: &'static str,
        (rows, kv, nh, nkv, hd): (usize, usize, usize, usize, usize),
        stem: &'static str,
        tune: &'static [(&'static str, &'static str)],
    ) -> Self {
        Self {
            family,
            kind: Kind::Attention,
            rows,
            kv,
            nh,
            nkv,
            hd,
            stem,
            no_coopmat: false,
            ramp: false,
            tune,
        }
    }

    pub(super) const fn on_ramp(self) -> Self {
        Self { ramp: true, ..self }
    }

    pub(super) const fn without_coopmat(self) -> Self {
        Self {
            no_coopmat: true,
            ..self
        }
    }
}

/// The decode split's chunk floor, pinned so the chunk does not move with a device's row.
pub(super) const DECODE_TUNE: &[(&str, &str)] = &[("attn_split.decode_min_chunk", "64")];

/// The rows-batched split-K tier (`attn_partial_mrows_c256`, one head per workgroup, 32-lane
/// subgroups): forces the tier on and raises `attn_flash.min_rows` to 64 so shapes below 64 rows
/// always land on `attn_partial_mrows_c256` regardless of device tuning rows.
pub(super) const MROWS_SG32_TUNE: &[(&str, &str)] = &[
    ("attn_mrows.mode", "force"),
    ("attn_mrows.gqa_heads", "1"),
    ("attn_mrows.subgroup", "32"),
    ("attn_flash.min_rows", "64"),
];

/// The 16-lane twin (`attn_partial_mrows_c256_sg16`, four 16-lane subgroups per workgroup).
/// Devices that cannot pin subgroup width 16 resolve `attn_mrows.subgroup` back to 32 and skip.
pub(super) const MROWS_SG16_TUNE: &[(&str, &str)] = &[
    ("attn_mrows.mode", "force"),
    ("attn_mrows.gqa_heads", "1"),
    ("attn_mrows.subgroup", "16"),
    ("attn_flash.min_rows", "64"),
];

/// The flash parameters that pick a build, pinned to one path: `row_own` takes `attn_flash_own`,
/// the rest keep the bm=64 warp tile without the fold, the subgroup-row and cm2 builds.
macro_rules! flash_tune {
    ($row_own:literal, $splits:literal) => {
        &[
            ("attn_flash.row_own", $row_own),
            ("attn_flash.splits", $splits),
            ("attn_flash.warp", "true"),
            ("attn_flash.force_bm32", "false"),
            ("attn_flash.sg_rows", "false"),
            ("attn_flash.gqa_fold", "false"),
            ("attn_flash.coopmat2", "false"),
            ("attn_flash.stage", "false"),
            ("attn_flash.kv_bda", "false"),
            ("attn_flash.fresh_acc", "false"),
            ("attn_flash.hd256", "true"),
        ]
    };
}
pub(super) use flash_tune;

/// `attn_nc_fa`'s build: two heads a workgroup of 32 rows and the unrolled P·V loop.
pub(super) const NC_FA_TUNE: &[(&str, &str)] = &[
    ("attn_nc_fa.gqa_heads", "2"),
    ("attn_nc_fa.rows", "32"),
    ("attn_nc_fa.pv_unroll8", "true"),
];

/// The 8x8x16 cooperative-matrix flash tile with `$heads` query heads a workgroup.
macro_rules! cm8_tune {
    ($heads:literal) => {
        &[("attn_flash.cm8", "true"), ("attn_nc_fa.gqa_heads", $heads)]
    };
}

pub(super) const MLA_SG_TUNE: &[(&str, &str)] = &[("mla.sg_enabled", "true")];
pub(super) const MLA_SCALAR_TUNE: &[(&str, &str)] = &[("mla.sg_enabled", "false")];

/// Every case. Head dims and GQA ratios are the models': 128 with 4 query heads a KV head
/// (Qwen3, Llama 3), 64 (Llama 3.2 1B), 256 with 8 (Gemma 3).
pub(super) fn cases() -> Vec<AttnCase> {
    let a = AttnCase::attention;
    let mla = |rows, kv, (sg, ff, bias): (bool, bool, bool), stem| AttnCase {
        family: "attn_mla",
        kind: Kind::Mla { sg, ff, bias },
        rows,
        kv,
        nh: MLA_NH,
        nkv: 1,
        hd: MLA_LORA,
        stem,
        no_coopmat: false,
        ramp: false,
        tune: if sg { MLA_SG_TUNE } else { MLA_SCALAR_TUNE },
    };
    let online = |rows, nh, nkv, hd| AttnCase {
        family: "attn_online",
        kind: Kind::Online,
        rows,
        kv: rows,
        nh,
        nkv,
        hd,
        stem: "attention",
        no_coopmat: false,
        ramp: false,
        tune: &[],
    };
    vec![
        // Decode: at most one chunk's keys take the scalar kernel, more the split.
        a(
            "attn_decode",
            (1, SHALLOW, 32, 8, 128),
            "attn_kv",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, 512, 32, 8, 128),
            "attn_partial",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, DEEP, 32, 8, 128),
            "attn_partial",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, DEEP, 32, 8, 64),
            "attn_partial",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, DEEP, 8, 1, 256),
            "attn_partial",
            DECODE_TUNE,
        ),
        a(
            "attn_decode",
            (1, 16384, 32, 8, 128),
            "attn_partial",
            DECODE_TUNE,
        ),
        // Rows-batched split-K (`attn_partial_mrows_c256`, 32-lane and 16-lane builds): full 4-row
        // group, ragged last row-group with a non-multiple-of-chunk tail, deep KV at hd 128 and 64
        // (hd 64 exercises the `d4 < hd4` guard on sg16's second vec4), and the default 8192 min_kv.
        a(
            "attn_mrows",
            (4, 512, 8, 2, 128),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (7, 512 + 77, 8, 2, 128),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (4, DEEP, 8, 2, 128),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (4, DEEP, 8, 4, 64),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (4, 8192, 8, 2, 128),
            "attn_partial_mrows_c256",
            MROWS_SG32_TUNE,
        ),
        a(
            "attn_mrows",
            (4, 512, 8, 2, 128),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        a(
            "attn_mrows",
            (7, 512 + 77, 8, 2, 128),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        a(
            "attn_mrows",
            (4, DEEP, 8, 2, 128),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        a(
            "attn_mrows",
            (4, DEEP, 8, 4, 64),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        a(
            "attn_mrows",
            (4, 8192, 8, 2, 128),
            "attn_partial_mrows_c256_sg16",
            MROWS_SG16_TUNE,
        ),
        // Flash prefill: one split at shallow depth, four at depth; the accumulator-O and the
        // shared-O builds.
        a(
            "attn_flash",
            (64, SHALLOW, 8, 2, 128),
            "attn_flash_own",
            flash_tune!("true", "1"),
        ),
        a(
            "attn_flash",
            (64, DEEP, 8, 2, 128),
            "attn_flash_own",
            flash_tune!("true", "4"),
        ),
        a(
            "attn_flash",
            (64, DEEP, 8, 2, 128),
            "attn_flash_warp",
            flash_tune!("false", "4"),
        ),
        a(
            "attn_flash",
            (128, 512, 8, 2, 128),
            "attn_flash_warp",
            flash_tune!("false", "1"),
        ),
        // Each flash build again on scores that climb along the keys: on the seeded inputs a
        // row's running max settles after a few blocks, so a kernel rounding P against another
        // block's max than it declares moves fewer P there than here, where the max moves inside
        // every half block at 512 keys and many of them at 4096 ([`ramp_inputs`],
        // [`a_planted_wrong_kv_tile_exceeds_the_bound`]).
        a(
            "attn_flash",
            (64, 512, 8, 2, 128),
            "attn_flash_own",
            flash_tune!("true", "1"),
        )
        .on_ramp(),
        a(
            "attn_flash",
            (64, DEEP, 8, 2, 128),
            "attn_flash_own",
            flash_tune!("true", "4"),
        )
        .on_ramp(),
        a(
            "attn_flash",
            (64, DEEP, 8, 2, 128),
            "attn_flash_warp",
            flash_tune!("false", "4"),
        )
        .on_ramp(),
        // The head-dim-256 flash build, the one build at that head dim, on both kinds of inputs.
        a(
            "attn_flash",
            (64, SHALLOW, 8, 1, 256),
            "attn_flash_own_bm16_hd256",
            flash_tune!("false", "1"),
        ),
        a(
            "attn_flash",
            (64, DEEP, 8, 1, 256),
            "attn_flash_own_bm16_hd256",
            flash_tune!("false", "4"),
        ),
        a(
            "attn_flash",
            (64, 512, 8, 1, 256),
            "attn_flash_own_bm16_hd256",
            flash_tune!("false", "1"),
        )
        .on_ramp(),
        a(
            "attn_flash",
            (64, DEEP, 8, 1, 256),
            "attn_flash_own_bm16_hd256",
            flash_tune!("false", "4"),
        )
        .on_ramp(),
        // The 576/512 latent-attention flash core: unequal K/V widths (576/512, V stride 576) and
        // 20 query heads over 1 KV head, shallow (1 split) and deep (4 splits), on both seeded
        // and ramp inputs.
        AttnCase::mla_flash(16, SHALLOW, 20, flash_tune!("true", "1")),
        AttnCase::mla_flash(16, DEEP, 20, flash_tune!("true", "4")),
        AttnCase::mla_flash(16, 512, 20, flash_tune!("true", "1")).on_ramp(),
        AttnCase::mla_flash(16, DEEP, 20, flash_tune!("true", "4")).on_ramp(),
        // The flash tile on 8x8x16 cooperative matrices, where a device has them: both head dims,
        // each with one, two and four query heads a workgroup, and each build on two KV heads, so
        // that one which reads head 0 for every head shows.
        a(
            "attn_flash_cm8",
            (64, SHALLOW, 8, 2, 128),
            "attn_flash_cm8_hd128_g2",
            cm8_tune!("2"),
        ),
        a(
            "attn_flash_cm8",
            (64, DEEP, 8, 2, 128),
            "attn_flash_cm8_hd128_g2",
            cm8_tune!("2"),
        ),
        a(
            "attn_flash_cm8",
            (64, 512, 8, 2, 128),
            "attn_flash_cm8_hd128",
            cm8_tune!("1"),
        ),
        a(
            "attn_flash_cm8",
            (64, 512, 8, 2, 128),
            "attn_flash_cm8_hd128_g4",
            cm8_tune!("4"),
        ),
        a(
            "attn_flash_cm8",
            (64, 512, 8, 2, 256),
            "attn_flash_cm8_hd256_g2",
            cm8_tune!("2"),
        ),
        a(
            "attn_flash_cm8",
            (64, DEEP, 8, 1, 256),
            "attn_flash_cm8_hd256_g2",
            cm8_tune!("2"),
        ),
        a(
            "attn_flash_cm8",
            (64, 512, 8, 2, 256),
            "attn_flash_cm8_hd256",
            cm8_tune!("1"),
        ),
        a(
            "attn_flash_cm8",
            (64, 512, 8, 2, 256),
            "attn_flash_cm8_hd256_g4",
            cm8_tune!("4"),
        ),
        // The fma flash tile, cooperative matrices masked so every device takes it.
        a(
            "attn_nc_fa",
            (64, SHALLOW, 8, 2, 128),
            "attn_nc_fa_hd128_g2",
            NC_FA_TUNE,
        )
        .without_coopmat(),
        a(
            "attn_nc_fa",
            (64, DEEP, 8, 2, 128),
            "attn_nc_fa_hd128_g2",
            NC_FA_TUNE,
        )
        .without_coopmat(),
        a(
            "attn_nc_fa",
            (64, DEEP, 8, 4, 64),
            "attn_nc_fa_hd128_g2",
            NC_FA_TUNE,
        )
        .without_coopmat(),
        a(
            "attn_nc_fa",
            (64, 512, 8, 1, 256),
            "attn_nc_fa_hd256_g2",
            NC_FA_TUNE,
        )
        .without_coopmat(),
        // Latent attention, both tiers and the subgroup variants with frequency factors / key bias.
        mla(1, SHALLOW, (true, false, false), "mla_sg"),
        mla(1, DEEP, (true, false, false), "mla_sg"),
        mla(4, 512, (true, false, false), "mla_sg"),
        mla(1, SHALLOW, (true, true, false), "mla_sg_ff"),
        mla(1, DEEP, (true, true, false), "mla_sg_ff"),
        mla(4, 512, (true, true, false), "mla_sg_ff"),
        mla(1, SHALLOW, (true, false, true), "mla_sg_bias"),
        mla(1, DEEP, (true, false, true), "mla_sg_bias"),
        mla(4, 512, (true, false, true), "mla_sg_bias"),
        mla(1, SHALLOW, (true, true, true), "mla_sg_ff_bias"),
        mla(1, DEEP, (true, true, true), "mla_sg_ff_bias"),
        mla(4, 512, (true, true, true), "mla_sg_ff_bias"),
        mla(1, SHALLOW, (false, false, false), "mla"),
        mla(1, DEEP, (false, false, false), "mla"),
        // `attn.comp` attends its own rows: as many keys as rows.
        online(SHALLOW, 8, 2, 128),
        online(512, 8, 2, 64),
    ]
}

/// The table's case id for the row of `stem`.
pub(super) fn family_of(stem: &str) -> Result<&'static str, String> {
    let row = row_of(TABLE, stem)?;
    row.case
        .ok_or_else(|| format!("the row of `{stem}` names no case"))
}
