//! The scratch intervals collected so far, and the activation memo that extends them.

use super::*;

#[derive(Clone)]
pub(super) struct ActiveMemo {
    pub(super) key: (TensorId, usize, usize, &'static str),
    slots: Vec<(&'static str, usize, usize)>,
}

pub(super) struct ScratchBuilder {
    pub(super) extra: Vec<ExtraScratch>,
    pub(super) planned: HashMap<(usize, &'static str, usize), usize>,
    pub(super) active_memo: Option<ActiveMemo>,
}

impl ScratchBuilder {
    pub(super) fn new() -> Self {
        Self {
            extra: Vec::new(),
            planned: HashMap::new(),
            active_memo: None,
        }
    }

    pub(super) fn add_op_local(&mut self, op_idx: usize, tag: &'static str, bytes: usize) {
        self.add_op_span(op_idx, op_idx, tag, bytes);
    }

    pub(super) fn add_op_span(
        &mut self,
        first_op: usize,
        last_op: usize,
        tag: &'static str,
        bytes: usize,
    ) {
        self.add_op_span_for(first_op, first_op, last_op, tag, bytes);
    }

    /// [`Self::add_op_span`] for scratch that `op_idx` asks for, where that is not the first op of
    /// the span: a fold lowered at `op_idx` may read a tensor the graph reads for the last time
    /// before it.
    pub(super) fn add_op_span_for(
        &mut self,
        op_idx: usize,
        first_op: usize,
        last_op: usize,
        tag: &'static str,
        bytes: usize,
    ) {
        let aligned = bytes.max(4).next_multiple_of(4);
        if crate::buffer::check_bindable_size(aligned).is_err() {
            return;
        }
        if self.planned.contains_key(&(op_idx, tag, aligned)) {
            return;
        }
        let id = self.extra.len();
        self.extra.push(ExtraScratch {
            id: id as u32,
            size: aligned,
            first_op,
            last_op,
        });
        self.planned.insert((op_idx, tag, aligned), id);
    }

    pub(super) fn add_q8_unmemoized(
        &mut self,
        op_idx: usize,
        m: usize,
        in_f: usize,
        tags: (&'static str, &'static str, &'static str),
    ) {
        let nblk = in_f / 32;
        self.add_op_local(op_idx, tags.0, m * in_f);
        self.add_op_local(op_idx, tags.1, m * nblk * 2);
        self.add_op_local(op_idx, tags.2, m * nblk * 2);
    }

    pub(super) fn use_memo(
        &mut self,
        op_idx: usize,
        memo_prev: Option<ActiveMemo>,
        key: (TensorId, usize, usize, &'static str),
        specs: &[(&'static str, usize)],
    ) {
        if let Some(prev) = memo_prev
            && prev.key == key
        {
            for &(tag, aligned, extra_idx) in &prev.slots {
                self.extra[extra_idx].last_op = self.extra[extra_idx].last_op.max(op_idx);
                self.planned.insert((op_idx, tag, aligned), extra_idx);
            }
            self.active_memo = Some(prev);
            return;
        }
        let mut slots = Vec::with_capacity(specs.len());
        for &(tag, bytes) in specs {
            let aligned = bytes.max(4).next_multiple_of(4);
            if crate::buffer::check_bindable_size(aligned).is_err() {
                continue;
            }
            let id = self.extra.len();
            self.extra.push(ExtraScratch {
                id: id as u32,
                size: aligned,
                first_op: op_idx,
                last_op: op_idx,
            });
            self.planned.insert((op_idx, tag, aligned), id);
            slots.push((tag, aligned, id));
        }
        self.active_memo = Some(ActiveMemo { key, slots });
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "op index, prior memo state, activation key, and pool/memo tags"
    )]
    pub(super) fn use_q8_memo(
        &mut self,
        op_idx: usize,
        memo_prev: Option<ActiveMemo>,
        tid: TensorId,
        m: usize,
        in_f: usize,
        tags: (&'static str, &'static str, &'static str),
        memo_tag: &'static str,
    ) {
        let nblk = in_f / 32;
        let specs = [
            (tags.0, m * in_f),
            (tags.1, m * nblk * 2),
            (tags.2, m * nblk * 2),
        ];
        self.use_memo(op_idx, memo_prev, (tid, m, in_f, memo_tag), &specs);
    }

    pub(super) fn use_q8_consumer_memo(
        &mut self,
        op_idx: usize,
        tid: TensorId,
        m: usize,
        in_f: usize,
        consumer: Q8Consumer,
    ) {
        let nblk = in_f / 32;
        let r = consumer.alloc_rows;
        if let Some((qlo_tag, slo_tag)) = consumer.lo_tags {
            let specs = [
                (consumer.tags.0, r * in_f),
                (consumer.tags.1, r * nblk * 2),
                (consumer.tags.2, r * nblk * 2),
                (qlo_tag, r * in_f),
                (slo_tag, r * nblk * 4),
            ];
            self.use_memo(op_idx, None, (tid, m, in_f, consumer.memo_tag), &specs);
        } else {
            let specs = [
                (consumer.tags.0, r * in_f),
                (consumer.tags.1, r * nblk * 2),
                (consumer.tags.2, r * nblk * 2),
            ];
            self.use_memo(op_idx, None, (tid, m, in_f, consumer.memo_tag), &specs);
        }
    }
}
