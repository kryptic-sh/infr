//! The table as sorted text, what a cache of emulated runs keys by.

use super::{AttnEmu, Emulation, EntryKey, SumOrder};
use infr_core::precision::Part;

/// `key`'s op and forward as the fingerprint writes them: an op filed for every forward as its
/// key alone.
fn key_text(key: EntryKey, part: Option<Part>) -> String {
    let (phase, graph, index, forward) = key;
    let op = match part {
        Some(part) => format!("{:?}", (phase, graph, index, part)),
        None => format!("{:?}", (phase, graph, index)),
    };
    match forward {
        Some(f) => format!("{op} forward {f}"),
        None => op,
    }
}

/// An attention entry as text. The key grid (`kv_tile_aligned`) is written only where it is on, as
/// the sum order below is: a stored report of kernels without one keeps its text.
fn attention_text(a: &AttnEmu) -> String {
    let AttnEmu {
        q,
        k,
        v,
        s,
        p,
        q_scaled,
        kv_tile,
        kv_tile_aligned,
    } = a;
    let aligned = if *kv_tile_aligned {
        ", kv_tile_aligned: true"
    } else {
        ""
    };
    format!(
        "AttnEmu {{ q: {q:?}, k: {k:?}, v: {v:?}, s: {s:?}, p: {p:?}, q_scaled: {q_scaled:?}, \
         kv_tile: {kv_tile:?}{aligned} }}"
    )
}

impl Emulation {
    /// The table as text, field by field and sorted, so that two tables that round alike read
    /// alike and two that differ anywhere read differently: what a cache of runs on this
    /// emulation keys by. An op filed forward by forward writes each forward's entry with its
    /// number, an op filed for every forward writes no forward, and each graph the GPU run
    /// counted writes its forward count and replayed forwards. It is built from the logical
    /// entries, never from the maps' iteration order or their memory. The graph ids it holds
    /// hash through `DefaultHasher`, which std does not keep stable across Rust releases: a
    /// toolchain change can only make a cache keyed by this miss, never serve the wrong run.
    pub fn fingerprint(&self) -> String {
        let mut lines: Vec<String> = Vec::new();
        lines.extend(
            self.linears
                .iter()
                .map(|(&(k, part), v)| format!("linear {} {v:?}", key_text(k, Some(part)))),
        );
        lines.extend(
            self.kv_source
                .iter()
                .map(|(&k, v)| format!("kv {} {v:?}", key_text(k, None))),
        );
        // A line only where an order was filed: a table with none writes nothing about orders.
        // It says whether the emulation computes in the order, which the orders filed do not: a
        // kernel of the part may have declared none.
        lines.extend(self.orders.iter().map(|(&(k, part), v)| {
            let computed = part == Part::Whole && self.computed.contains_key(&k);
            let computed = if computed { " computed" } else { "" };
            format!("order {} {v:?}{computed}", key_text(k, Some(part)))
        }));
        lines.extend(self.known.iter().map(|k| format!("known {k:?}")));
        lines.extend(self.graph_forwards.iter().map(|((phase, graph), f)| {
            format!(
                "forwards {:?} run {} replayed {:?}",
                (phase, graph),
                f.run,
                f.replayed
            )
        }));
        lines.extend(
            self.attention
                .iter()
                .map(|(&k, v)| format!("attention {} {}", key_text(k, None), attention_text(v))),
        );
        if let Some((parts, kv)) = &self.uniform {
            lines.extend(parts.iter().map(|(p, v)| format!("uniform {p:?} {v:?}")));
            lines.push(format!("uniform kv {kv:?}"));
        }
        if let Some(o) = &self.uniform_order {
            lines.push(format!("uniform order {o:?} computed"));
        }
        if let Some(a) = &self.uniform_attention {
            lines.push(format!("uniform attention {}", attention_text(a)));
        }
        // Only a non-default order is written: a fingerprint with no such line is that of the
        // default order.
        if self.sum_order != SumOrder::Forward {
            lines.push(format!("sum_order {:?}", self.sum_order));
        }
        lines.sort();
        lines.join("\n")
    }
}
