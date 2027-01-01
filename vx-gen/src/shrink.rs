//! Makes the decisions of a failing program smaller, while the program still fails the same way.
//!
//! The shrinker works on the list of decisions, not on the program. Because option 0 of every
//! decision is the simplest choice, a smaller list gives a smaller program. The generator also
//! records which part of the list makes each statement and each expression. So the shrinker can
//! delete a whole statement, or replace a whole expression with the simplest one, and the
//! decisions after it keep their meaning.
//!
//! This is not proptest's shrinker: proptest removes one number of a list in each step, and here
//! each step runs `vxc`, which takes up to a second.

use std::cmp::Reverse;
use std::collections::HashSet;

use crate::choices::{Span, SpanKind};

/// A list of decisions, and the spans that the generator recorded for it.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub data: Vec<u32>,
    pub spans: Vec<Span>,
}

/// Shrinks `start`. `still_fails` runs one list. When the program still fails in the same way,
/// it returns the decisions that the generator really read, and their spans. `budget` is the
/// most calls to `still_fails`.
pub fn shrink(
    start: Candidate,
    budget: usize,
    still_fails: impl FnMut(&[u32]) -> Option<Candidate>,
) -> Vec<u32> {
    let mut s = Shrinker {
        best: start,
        tried: HashSet::new(),
        calls: 0,
        budget,
        still_fails,
    };
    s.run();
    s.best.data
}

struct Shrinker<F> {
    best: Candidate,
    /// Lists that were already run, so no list runs twice.
    tried: HashSet<Vec<u32>>,
    calls: usize,
    budget: usize,
    still_fails: F,
}

/// The budget ended.
struct OutOfBudget;

impl<F: FnMut(&[u32]) -> Option<Candidate>> Shrinker<F> {
    fn run(&mut self) {
        while let Ok(true) = self.round() {}
    }

    /// One pass of every method. Returns true when the list became smaller.
    fn round(&mut self) -> Result<bool, OutOfBudget> {
        let mut improved = self.spans()?;
        improved |= self.delete_runs()?;
        improved |= self.lower_numbers()?;
        Ok(improved)
    }

    /// Tries `candidate`. Returns true when it still fails and is smaller than the best list.
    fn attempt(&mut self, candidate: Vec<u32>) -> Result<bool, OutOfBudget> {
        if !self.tried.insert(candidate.clone()) {
            return Ok(false);
        }
        if self.calls >= self.budget {
            return Err(OutOfBudget);
        }
        self.calls += 1;
        match (self.still_fails)(&candidate) {
            Some(c) if smaller(&c.data, &self.best.data) => {
                self.best = c;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Deletes whole statements and replaces whole expressions, the longest first.
    fn spans(&mut self) -> Result<bool, OutOfBudget> {
        let mut improved = false;
        'again: loop {
            let mut spans = self.best.spans.clone();
            spans.sort_by_key(|s| Reverse(s.end - s.start));
            for span in spans {
                let before = &self.best.data[..span.start];
                let after = &self.best.data[span.end..];
                let len = span.end - span.start;
                let candidates: Vec<Vec<u32>> = match span.kind {
                    SpanKind::Stmt => vec![[before, after].concat()],
                    // An integer literal 0 takes 3 zeros, `false` takes 2.
                    SpanKind::Expr => [3, 2, 1]
                        .into_iter()
                        .filter(|k| *k < len)
                        .map(|k| [before, &vec![0; k][..], after].concat())
                        .collect(),
                };
                for c in candidates {
                    if self.attempt(c)? {
                        improved = true;
                        continue 'again;
                    }
                }
            }
            return Ok(improved);
        }
    }

    /// Removes runs of numbers: first long runs, then shorter ones.
    fn delete_runs(&mut self) -> Result<bool, OutOfBudget> {
        let mut improved = false;
        let mut size = (self.best.data.len() / 2).max(1);
        loop {
            let mut i = 0;
            while i + size <= self.best.data.len() {
                let mut c = self.best.data.clone();
                c.drain(i..i + size);
                if self.attempt(c)? {
                    improved = true;
                } else {
                    i += size;
                }
            }
            if size == 1 {
                return Ok(improved);
            }
            size /= 2;
        }
    }

    /// Makes single numbers smaller: first 0, then half the value.
    fn lower_numbers(&mut self) -> Result<bool, OutOfBudget> {
        let mut improved = false;
        let mut i = 0;
        while i < self.best.data.len() {
            let v = self.best.data[i];
            if v != 0 {
                let mut c = self.best.data.clone();
                c[i] = 0;
                if self.attempt(c)? {
                    improved = true;
                } else if v > 1 {
                    let mut c = self.best.data.clone();
                    c[i] = v / 2;
                    improved |= self.attempt(c)?;
                }
            }
            i += 1;
        }
        Ok(improved)
    }
}

/// Shorter is smaller. At the same length, the list with the first smaller number is smaller.
fn smaller(a: &[u32], b: &[u32]) -> bool {
    (a.len(), a) < (b.len(), b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(data: &[u32]) -> Candidate {
        Candidate {
            data: data.to_vec(),
            spans: Vec::new(),
        }
    }

    #[test]
    fn shrinks_to_the_numbers_that_the_failure_needs() {
        // The "program" fails when the list contains a number of at least 100.
        let start = plain(&[5, 9, 300, 7, 1, 2, 3]);
        let out = shrink(start, 1000, |c| {
            c.iter().any(|v| *v >= 100).then(|| plain(c))
        });
        assert_eq!(out.len(), 1);
        assert!((100..300).contains(&out[0]));
    }

    #[test]
    fn deletes_a_statement_span_in_one_step() {
        // Numbers 1, 2 and 3 make one statement. The failure needs only the 9.
        let start = Candidate {
            data: vec![1, 2, 3, 9],
            spans: vec![Span {
                start: 0,
                end: 3,
                kind: SpanKind::Stmt,
            }],
        };
        let mut calls = 0;
        let out = shrink(start, 1, |c| {
            calls += 1;
            c.contains(&9).then(|| plain(c))
        });
        assert_eq!(out, vec![9]);
        assert_eq!(calls, 1);
    }

    #[test]
    fn stops_at_the_budget() {
        let mut calls = 0;
        // No candidate fails, so the shrinker keeps trying until the budget ends.
        shrink(plain(&[1; 64]), 10, |_| {
            calls += 1;
            None
        });
        assert_eq!(calls, 10);
    }
}
