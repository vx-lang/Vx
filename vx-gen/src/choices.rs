//! The list of decisions that makes one program.
//!
//! Every decision of the generator reads the next number from this list. Option 0 of every
//! decision is the simplest choice. So a shorter list, or a list with smaller numbers, gives a
//! smaller program, and the shrinker in `shrink.rs` can make a failing program small by working
//! on the numbers alone.

/// A small, fast random number generator (SplitMix64). The generator needs no better one.
#[derive(Clone, Debug)]
pub struct SplitMix(u64);

impl SplitMix {
    pub fn new(seed: u64) -> Self {
        SplitMix(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// What a span of decisions makes. The shrinker treats the two kinds differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanKind {
    /// One statement, with the "add one more?" decision before it. Deleting the span deletes
    /// the statement, and the decisions after it keep their meaning.
    Stmt,
    /// One expression. Replacing the span with a few zeros gives the simplest expression.
    Expr,
}

/// A run of decisions that makes one statement or one expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub kind: SpanKind,
}

/// The decisions of one program.
pub struct Choices {
    data: Vec<u32>,
    at: usize,
    spans: Vec<Span>,
    /// When set, a read past the end of `data` draws a random number and records it. When not
    /// set, a read past the end gives 0, the simplest option.
    rng: Option<SplitMix>,
}

impl Choices {
    /// New random decisions from a seed. Each decision is recorded, so `used()` can replay them.
    pub fn random(seed: u64) -> Self {
        Choices {
            data: Vec::new(),
            at: 0,
            spans: Vec::new(),
            rng: Some(SplitMix::new(seed)),
        }
    }

    /// The decisions of a known program with a few small changes, made from `seed`: a number
    /// set to a random value or to 0, a short span deleted, or a span copied to another place.
    /// After the end, decisions are random, so the program can also grow. Most decisions stay
    /// the same, so the new program keeps most of the known one.
    pub fn mutated(base: &[u32], seed: u64) -> Self {
        let mut rng = SplitMix::new(seed);
        let mut data = base.to_vec();
        let changes = 1 + rng.next_u64() % 4;
        for _ in 0..changes {
            if data.is_empty() {
                break;
            }
            let len = data.len() as u64;
            let at = (rng.next_u64() % len) as usize;
            match rng.next_u64() % 4 {
                0 => data[at] = rng.next_u64() as u32,
                1 => data[at] = 0,
                2 => {
                    let end = (at + 1 + (rng.next_u64() % 8) as usize).min(data.len());
                    data.drain(at..end);
                }
                _ => {
                    let end = (at + 1 + (rng.next_u64() % 8) as usize).min(data.len());
                    let span: Vec<u32> = data[at..end].to_vec();
                    let to = (rng.next_u64() % len) as usize;
                    data.splice(to..to, span);
                }
            }
        }
        Choices {
            data,
            at: 0,
            spans: Vec::new(),
            rng: Some(rng),
        }
    }

    /// The decisions in `data`. After the end of `data`, every decision is 0.
    pub fn replay(data: &[u32]) -> Self {
        Choices {
            data: data.to_vec(),
            at: 0,
            spans: Vec::new(),
            rng: None,
        }
    }

    /// A number in `0..n`. 0 is always the simplest option.
    pub fn pick(&mut self, n: u32) -> u32 {
        assert!(n > 0, "a decision needs at least one option");
        let v = if self.at < self.data.len() {
            self.data[self.at]
        } else if let Some(rng) = &mut self.rng {
            let v = rng.next_u64() as u32;
            self.data.push(v);
            v
        } else {
            0
        };
        self.at += 1;
        v % n
    }

    /// A yes or no decision. No (`false`) is the simplest option.
    pub fn flip(&mut self) -> bool {
        self.pick(2) == 1
    }

    /// "Add one more?" A random list says yes with the chance (n - 1) / n. No is option 0.
    pub fn more(&mut self, n: u32) -> bool {
        self.pick(n) != 0
    }

    /// The position of the next decision. Give it to `end_span` when the statement or the
    /// expression is complete.
    pub fn begin_span(&self) -> usize {
        self.at
    }

    pub fn end_span(&mut self, start: usize, kind: SpanKind) {
        if self.at > start {
            self.spans.push(Span {
                start,
                end: self.at,
                kind,
            });
        }
    }

    /// The spans inside the decisions that `used()` returns.
    pub fn spans(&self) -> Vec<Span> {
        let len = self.at.min(self.data.len());
        self.spans
            .iter()
            .copied()
            .filter(|s| s.end <= len)
            .collect()
    }

    /// The decisions that the generator read, in order. Replaying them gives the same program.
    pub fn used(&self) -> Vec<u32> {
        let end = self.at.min(self.data.len());
        self.data[..end].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_of_used_decisions_gives_the_same_decisions() {
        let mut a = Choices::random(7);
        let first: Vec<u32> = (0..50).map(|i| a.pick(i % 9 + 1)).collect();
        let mut b = Choices::replay(&a.used());
        let second: Vec<u32> = (0..50).map(|i| b.pick(i % 9 + 1)).collect();
        assert_eq!(first, second);
    }

    #[test]
    fn a_read_past_the_end_of_a_replay_gives_option_0() {
        let mut c = Choices::replay(&[5]);
        assert_eq!(c.pick(3), 2);
        assert_eq!(c.pick(3), 0);
        assert!(!c.flip());
        assert_eq!(c.used(), vec![5]);
    }
}
