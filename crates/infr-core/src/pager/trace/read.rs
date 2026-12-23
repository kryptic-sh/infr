//! Reading a recorded trace back: the parser and the replay that checks it.

use super::{Call, Outcome, PoolTrace, Tier, MAGIC};
use crate::pager::{BlockId, Insert, Pager, PagerStats, Resolution};
use std::fmt;
use std::io::BufRead;

/// A trace line the parser could not read.
#[derive(Debug)]
pub struct ParseError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pager trace line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ParseError {}

/// A parsed trace file.
#[derive(Debug)]
pub struct Parsed {
    /// One per pool, in header order.
    pub pools: Vec<PoolTrace>,
    /// A final line with no newline, dropped: what a write cut short leaves. Its events are
    /// missing from `pools`, so a replay of the pool it belonged to ends early.
    pub truncated: Option<ParseError>,
}

/// Whether each call that returns something carried its outcome (the `?` of the format,
/// in [`trace`](super)'s module doc).
#[derive(Clone, Copy, PartialEq)]
enum Recorded {
    Unknown,
    Yes,
    No,
}

/// Read a trace written by the recorder, one [`PoolTrace`] per pool, in header order.
pub fn parse(mut input: impl BufRead) -> Result<Parsed, ParseError> {
    let mut pools: Vec<(PoolTrace, Recorded)> = Vec::new();
    let mut raw = Vec::new();
    let mut n = 0;
    let mut truncated = None;
    loop {
        raw.clear();
        let got = input.read_until(b'\n', &mut raw).map_err(|e| ParseError {
            line: n + 1,
            message: e.to_string(),
        })?;
        if got == 0 {
            break;
        }
        n += 1;
        let err = |message: String| ParseError { line: n, message };
        if raw.last() != Some(&b'\n') {
            truncated = Some(err(format!(
                "final line has no newline (a cut-short write), dropped: `{}`",
                String::from_utf8_lossy(&raw)
            )));
            break;
        }
        raw.pop();
        let line = std::str::from_utf8(&raw).map_err(|e| err(e.to_string()))?;
        if n == 1 && line != MAGIC {
            return Err(err(format!("expected `{MAGIC}`, found `{line}`")));
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("pool ") {
            let trace = parse_header(rest).map_err(err)?;
            if pools.iter().any(|(p, _)| p.pool == trace.pool) {
                return Err(err(format!("pool {} declared twice", trace.pool)));
            }
            pools.push((trace, Recorded::Unknown));
            continue;
        }
        let (pool, call, outcome) = parse_event(line).map_err(err)?;
        let (p, recorded) = pools
            .iter_mut()
            .find(|(p, _)| p.pool == pool)
            .ok_or_else(|| err(format!("event for undeclared pool {pool}")))?;
        if !matches!(call, Call::BeginBatch | Call::Unpin(_)) {
            let this = if outcome.is_some() {
                Recorded::Yes
            } else {
                Recorded::No
            };
            if *recorded != Recorded::Unknown && *recorded != this {
                return Err(err(format!("pool {pool} mixes recorded outcomes with `?`")));
            }
            *recorded = this;
        }
        p.calls.push(call);
        p.outcomes.push(outcome.unwrap_or(Outcome::Done));
    }
    let pools = pools
        .into_iter()
        .map(|(mut p, recorded)| {
            if recorded == Recorded::No {
                p.outcomes.clear();
            }
            p
        })
        .collect();
    Ok(Parsed { pools, truncated })
}

/// One pool header, the line after its `pool ` prefix: a pool with no calls yet.
fn parse_header(rest: &str) -> Result<PoolTrace, String> {
    let mut f = rest.splitn(5, ' ');
    let mut next = |what: &str| f.next().ok_or_else(|| format!("header: no {what}"));
    let pool = num(next("pool")?)?;
    let tier = next("tier")?;
    let tier = Tier::parse(tier).ok_or_else(|| format!("unknown tier `{tier}`"))?;
    let n_slots: usize = num(next("n_slots")?)?;
    if n_slots == 0 || n_slots >= u32::MAX as usize {
        return Err(format!(
            "header: n_slots {n_slots} must be in 1..{}",
            u32::MAX
        ));
    }
    let n_blocks = num(next("n_blocks")?)?;
    let label = next("label").unwrap_or_default().to_string();
    Ok(PoolTrace {
        pool,
        tier,
        label,
        n_slots,
        n_blocks,
        calls: Vec::new(),
        outcomes: Vec::new(),
    })
}

fn num<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("`{s}` is not a number"))
}

/// One event line; the outcome is `None` for `?` (not recorded).
fn parse_event(line: &str) -> Result<(u32, Call, Option<Outcome>), String> {
    let f: Vec<&str> = line.split(' ').collect();
    let field = |i: usize| {
        f.get(i)
            .copied()
            .ok_or_else(|| format!("truncated event `{line}`"))
    };
    let pool: u32 = num(field(0)?)?;
    let op = field(1)?;
    // Each op's outcome (`None` for `?`) and how many fields the line must have.
    let resolution = |at: usize| -> Result<(Option<Outcome>, usize), String> {
        match field(at)? {
            "?" => Ok((None, at + 1)),
            "h" => Ok((
                Some(Outcome::Resolved(Resolution::Hit {
                    slot: num(field(at + 1)?)?,
                })),
                at + 2,
            )),
            "m" => {
                let slot = num(field(at + 1)?)?;
                let evicted = match field(at + 2)? {
                    "-" => None,
                    e => Some(num(e)?),
                };
                Ok((
                    Some(Outcome::Resolved(Resolution::Miss { slot, evicted })),
                    at + 3,
                ))
            }
            "-" => Ok((Some(Outcome::Refused), at + 1)),
            o => Err(format!("unknown outcome `{o}`")),
        }
    };
    let slot = |at: usize| -> Result<(Option<Outcome>, usize), String> {
        match field(at)? {
            "?" => Ok((None, at + 1)),
            "-" => Ok((Some(Outcome::Slot(None)), at + 1)),
            s => Ok((Some(Outcome::Slot(Some(num(s)?))), at + 1)),
        }
    };
    let (call, (outcome, len)) = if op == "b" {
        (Call::BeginBatch, (Some(Outcome::Done), 2))
    } else {
        let id: BlockId = num(field(2)?)?;
        match op {
            "t" => (Call::Touch(id), resolution(3)?),
            "c" => (Call::TouchCold(id), resolution(3)?),
            "s" => (Call::Schedule(id), resolution(3)?),
            "r" => {
                let insert = match field(3)? {
                    "m" => Insert::Mru,
                    "c" => Insert::Cold,
                    i => return Err(format!("unknown insert `{i}`")),
                };
                (Call::ResolveAndPin(id, insert), resolution(4)?)
            }
            "q" => (Call::PinIfResident(id), slot(3)?),
            "p" => (Call::Repin(id), slot(3)?),
            "e" => (Call::Evict(id), slot(3)?),
            "d" => (Call::Demote(id), slot(3)?),
            "u" => (Call::Unpin(id), (Some(Outcome::Done), 3)),
            "g" => {
                let len: u32 = num(field(3)?)?;
                if len == 0 {
                    return Err(format!("a zero-length group in `{line}`"));
                }
                let outcome = match field(4)? {
                    "?" => None,
                    "h" => Some(Outcome::Grouped(true)),
                    "-" => Some(Outcome::Grouped(false)),
                    o => return Err(format!("unknown group outcome `{o}`")),
                };
                (Call::TouchGroup(id, len), (outcome, 5))
            }
            o => return Err(format!("unknown op `{o}`")),
        }
    };
    if outcome == Some(Outcome::Refused) && !matches!(call, Call::ResolveAndPin(..)) {
        return Err(format!("`{op}` cannot be refused"));
    }
    if f.len() != len {
        return Err(format!("expected {len} fields in `{line}`"));
    }
    Ok((pool, call, outcome))
}

/// Where a replay first diverged from the recording.
#[derive(Debug, Clone, PartialEq)]
pub struct Divergence {
    /// Index into the pool's `calls`.
    pub at: usize,
    pub call: Call,
    pub recorded: Outcome,
    pub replayed: Outcome,
}

impl fmt::Display for Divergence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "call {} ({:?}) recorded {:?}, replayed {:?}",
            self.at, self.call, self.recorded, self.replayed
        )
    }
}

/// Replay `trace` into a fresh [`Pager`] of its slot count, checking every outcome against the
/// recorded one (when there are recorded outcomes), and return the pager's final counters.
pub fn replay(trace: &PoolTrace) -> Result<PagerStats, Divergence> {
    let mut p = Pager::new(trace.n_slots);
    for (at, &call) in trace.calls.iter().enumerate() {
        let replayed = call.apply(&mut p);
        if let Some(&recorded) = trace.outcomes.get(at) {
            if recorded != replayed {
                return Err(Divergence {
                    at,
                    call,
                    recorded,
                    replayed,
                });
            }
        }
    }
    Ok(p.stats())
}
