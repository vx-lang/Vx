//===- fact_list.rs - Vx Compiler ------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The prover's facts in a function, in order. Each `if`, `match` and loop copies the list, and
// the join after the branches compares the copies. So the list keeps its facts in shared chunks:
// a copy of the list copies one pointer for each chunk, a change copies only its chunk, and two
// copies of a chunk compare equal at the pointer. Each chunk also keeps the names in its facts,
// so a search for the facts about one variable skips the chunks that do not name it.
//
//===----------------------------------------------------------------------===//

use crate::hir::check_state::Fact;
use crate::symbol::Symbol;
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// The number of facts in each chunk but the last one.
const CHUNK: usize = 32;

#[derive(Clone, Default)]
struct Chunk {
    facts: Vec<Fact>,
    /// Each name in the facts of the chunk, with the number of times that the facts name it. A
    /// change of a fact changes the counts, so a name leaves with its last fact. Without this, a
    /// variable that the facts no longer name would make each later search visit the chunk.
    names: FxHashMap<Symbol, usize>,
    /// The number of facts of the chunk that name every variable, as `Fact::mentions` counts it.
    naming_every_variable: usize,
}

impl Chunk {
    fn push(&mut self, fact: Fact) {
        self.count_names(&fact);
        self.facts.push(fact);
    }

    fn replace(&mut self, at: usize, fact: Fact) {
        self.count_names(&fact);
        let old = std::mem::replace(&mut self.facts[at], fact);
        self.uncount_names(&old);
    }

    fn truncate(&mut self, len: usize) {
        for fact in self.facts.split_off(len) {
            self.uncount_names(&fact);
        }
    }

    fn count_names(&mut self, fact: &Fact) {
        match fact.names() {
            Some(names) => {
                for name in names.iter() {
                    *self.names.entry(name.clone()).or_default() += 1;
                }
            }
            None => self.naming_every_variable += 1,
        }
    }

    fn uncount_names(&mut self, fact: &Fact) {
        match fact.names() {
            Some(names) => {
                for name in names.iter() {
                    let count = self.names.get_mut(name).expect("a counted name");
                    *count -= 1;
                    if *count == 0 {
                        self.names.remove(name);
                    }
                }
            }
            None => self.naming_every_variable -= 1,
        }
    }

    fn may_name(&self, name: &str) -> bool {
        self.naming_every_variable > 0 || self.names.contains_key(name)
    }

    fn may_name_any(&self, is_one: &impl Fn(&str) -> bool) -> bool {
        self.naming_every_variable > 0 || self.names.keys().any(|n| is_one(n))
    }
}

/// The prover's facts, in order. See the top of this file.
#[derive(Clone, Default)]
pub struct FactList {
    /// Each chunk but the last one holds `CHUNK` facts.
    chunks: Vec<Arc<Chunk>>,
    len: usize,
}

impl FactList {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn push(&mut self, fact: Fact) {
        if self.len.is_multiple_of(CHUNK) {
            self.chunks.push(Arc::new(Chunk {
                facts: Vec::with_capacity(CHUNK),
                ..Chunk::default()
            }));
        }
        Arc::make_mut(self.chunks.last_mut().expect("a chunk for the new fact")).push(fact);
        self.len += 1;
    }

    pub fn get(&self, at: usize) -> Option<&Fact> {
        (at < self.len).then(|| &self.chunks[at / CHUNK].facts[at % CHUNK])
    }

    pub fn last(&self) -> Option<&Fact> {
        self.get(self.len.checked_sub(1)?)
    }

    /// Replaces the fact at `at`. This copies its chunk when another list shares the chunk.
    pub fn set(&mut self, at: usize, fact: Fact) {
        assert!(at < self.len, "a fact at {at} of {}", self.len);
        Arc::make_mut(&mut self.chunks[at / CHUNK]).replace(at % CHUNK, fact);
    }

    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        self.chunks.truncate(len.div_ceil(CHUNK));
        if !len.is_multiple_of(CHUNK) {
            let last = self.chunks.last_mut().expect("the chunk of the last fact");
            Arc::make_mut(last).truncate(len % CHUNK);
        }
        self.len = len;
    }

    pub fn pop(&mut self) -> Option<Fact> {
        let last = self.last()?.clone();
        self.truncate(self.len - 1);
        Some(last)
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
        self.len = 0;
    }

    /// Removes the facts from `at` on, and gives them back as a new list.
    pub fn split_off(&mut self, at: usize) -> FactList {
        let tail = self.iter_from(at).cloned().collect();
        self.truncate(at);
        tail
    }

    pub fn iter(&self) -> impl Iterator<Item = &Fact> {
        self.iter_from(0)
    }

    /// The facts from `at` on, without a walk over the facts before it.
    pub fn iter_from(&self, at: usize) -> impl Iterator<Item = &Fact> {
        let first = at / CHUNK;
        let chunks = self.chunks.get(first..).unwrap_or(&[]);
        chunks.iter().enumerate().flat_map(move |(i, chunk)| {
            let skip = if i == 0 { at % CHUNK } else { 0 };
            chunk.facts.get(skip..).unwrap_or(&[]).iter()
        })
    }

    /// Gives each fact that may name `name` to `change`, and replaces it with the fact that
    /// `change` returns. A chunk that does not name `name` is not visited.
    pub fn rewrite_naming(&mut self, name: &str, change: impl FnMut(&Fact) -> Option<Fact>) {
        self.rewrite(|chunk| chunk.may_name(name), change);
    }

    /// As `rewrite_naming`, for the facts that may name a variable for which `is_one` is true.
    pub fn rewrite_naming_any(
        &mut self,
        is_one: impl Fn(&str) -> bool,
        change: impl FnMut(&Fact) -> Option<Fact>,
    ) {
        self.rewrite(|chunk| chunk.may_name_any(&is_one), change);
    }

    fn rewrite(
        &mut self,
        visit: impl Fn(&Chunk) -> bool,
        mut change: impl FnMut(&Fact) -> Option<Fact>,
    ) {
        for chunk in &mut self.chunks {
            if !visit(chunk) {
                continue;
            }
            let changes: Vec<(usize, Fact)> = (chunk.facts.iter().enumerate())
                .filter_map(|(at, fact)| Some((at, change(fact)?)))
                .collect();
            if changes.is_empty() {
                continue;
            }
            let chunk = Arc::make_mut(chunk);
            for (at, fact) in changes {
                chunk.replace(at, fact);
            }
        }
    }

    /// The positions where `self` and `other` hold different facts, in order. Both lists have one
    /// length. A chunk that the two lists share is not visited.
    pub fn changed_from(&self, other: &FactList) -> Vec<usize> {
        assert_eq!(self.len, other.len, "two copies of one list of facts");
        let mut changed = Vec::new();
        for (c, (a, b)) in self.chunks.iter().zip(&other.chunks).enumerate() {
            if Arc::ptr_eq(a, b) {
                continue;
            }
            for (at, (x, y)) in a.facts.iter().zip(&b.facts).enumerate() {
                if x != y {
                    changed.push(c * CHUNK + at);
                }
            }
        }
        changed
    }

    /// Whether the list starts with the facts of `prefix`. A shared chunk compares equal at its
    /// pointer.
    pub fn starts_with(&self, prefix: &FactList) -> bool {
        if prefix.len > self.len {
            return false;
        }
        let full = prefix.len / CHUNK;
        let full_chunks_agree = (self.chunks[..full].iter())
            .zip(&prefix.chunks[..full])
            .all(|(a, b)| Arc::ptr_eq(a, b) || a.facts == b.facts);
        full_chunks_agree
            && (prefix.iter_from(full * CHUNK))
                .zip(self.iter_from(full * CHUNK))
                .all(|(p, s)| p == s)
    }
}

impl std::ops::Index<usize> for FactList {
    type Output = Fact;
    fn index(&self, at: usize) -> &Fact {
        self.get(at).expect("a fact at this position")
    }
}

impl Extend<Fact> for FactList {
    fn extend<I: IntoIterator<Item = Fact>>(&mut self, facts: I) {
        for fact in facts {
            self.push(fact);
        }
    }
}

impl FromIterator<Fact> for FactList {
    fn from_iter<I: IntoIterator<Item = Fact>>(facts: I) -> Self {
        let mut list = FactList::default();
        list.extend(facts);
        list
    }
}

impl IntoIterator for FactList {
    type Item = Fact;
    type IntoIter = std::vec::IntoIter<Fact>;

    /// The facts, moved out of each chunk that no other list shares.
    fn into_iter(self) -> Self::IntoIter {
        let mut facts = Vec::with_capacity(self.len);
        for chunk in self.chunks {
            match Arc::try_unwrap(chunk) {
                Ok(chunk) => facts.extend(chunk.facts),
                Err(shared) => facts.extend(shared.facts.iter().cloned()),
            }
        }
        facts.into_iter()
    }
}

impl<'a> IntoIterator for &'a FactList {
    type Item = &'a Fact;
    type IntoIter = Box<dyn Iterator<Item = &'a Fact> + 'a>;

    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

impl std::fmt::Debug for FactList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax::{Expr, IdentifierExpr, Span};

    /// A fact that names only the variable `name`.
    fn about(name: &str) -> Fact {
        Fact::new(Expr::Identifier(IdentifierExpr::new(
            name.into(),
            Span::default(),
        )))
    }

    /// The facts `v0`, `v1`, ... up to `v{n-1}`.
    fn list(n: usize) -> FactList {
        (0..n).map(|i| about(&format!("v{i}"))).collect()
    }

    fn names(list: &FactList) -> Vec<String> {
        let name = |fact: &Fact| fact.names().expect("a name")[0].to_string();
        list.iter().map(name).collect()
    }

    #[test]
    fn a_list_keeps_its_facts_in_order_across_chunks() {
        let mut facts = list(2 * CHUNK + 3);
        assert_eq!(facts.len(), 2 * CHUNK + 3);
        assert_eq!(names(&facts)[CHUNK], format!("v{CHUNK}"));
        assert_eq!(facts.iter_from(CHUNK + 1).count(), CHUNK + 2);

        let tail = facts.split_off(CHUNK - 1);
        assert_eq!(facts.len(), CHUNK - 1);
        assert_eq!(names(&tail)[0], format!("v{}", CHUNK - 1));
        assert_eq!(tail.len(), CHUNK + 4);

        facts.truncate(0);
        assert!(facts.is_empty());
        facts.push(about("w"));
        assert_eq!(names(&facts), ["w"]);
    }

    /// A copy shares the chunks. A change copies one chunk, and only that chunk differs.
    #[test]
    fn a_change_to_a_copy_leaves_the_original_and_the_other_chunks() {
        let original = list(3 * CHUNK);
        let mut copy = original.clone();
        copy.set(CHUNK + 5, about("w"));

        assert_eq!(names(&original)[CHUNK + 5], format!("v{}", CHUNK + 5));
        assert_eq!(copy.changed_from(&original), [CHUNK + 5]);
        let shared = |c: usize| Arc::ptr_eq(&copy.chunks[c], &original.chunks[c]);
        assert!(
            shared(0) && !shared(1) && shared(2),
            "only the chunk of the change is new"
        );
    }

    /// A rewrite of the facts about `v40` gives `change` only the facts of the chunk that names
    /// `v40`.
    #[test]
    fn a_rewrite_visits_only_the_chunks_that_name_the_variable() {
        let mut facts = list(3 * CHUNK);
        let mut seen = 0;
        facts.rewrite_naming("v40", |fact| {
            seen += 1;
            fact.mentions("v40").then(|| about("w"))
        });
        assert_eq!(seen, CHUNK, "the facts of one chunk");
        assert_eq!(names(&facts)[40], "w");
    }

    /// The number of facts that a search for `name` visits.
    fn visits(facts: &mut FactList, name: &str) -> usize {
        let mut seen = 0;
        facts.rewrite_naming(name, |_| {
            seen += 1;
            None
        });
        seen
    }

    /// After a rewrite, a `set` or a `truncate` takes the facts about a variable out of a chunk,
    /// a search for the variable skips the chunk.
    #[test]
    fn a_search_skips_a_chunk_that_no_longer_names_the_variable() {
        // Each change is in a chunk of its own.
        let mut facts = list(3 * CHUNK);
        facts.set(3, about("w"));
        facts.rewrite_naming("v40", |fact| fact.mentions("v40").then(|| about("w")));
        facts.truncate(3 * CHUNK - 2);

        assert_eq!(visits(&mut facts, "v3"), 0, "after a set");
        assert_eq!(visits(&mut facts, "v40"), 0, "after a rewrite");
        let removed = format!("v{}", 3 * CHUNK - 1);
        assert_eq!(visits(&mut facts, &removed), 0, "after a truncate");
        assert_eq!(
            visits(&mut facts, "w"),
            2 * CHUNK,
            "the first two chunks name w"
        );
    }

    #[test]
    fn a_list_starts_with_its_first_facts() {
        let facts = list(CHUNK + 4);
        let mut prefix = facts.clone();
        prefix.truncate(CHUNK + 2);
        assert!(facts.starts_with(&prefix));
        prefix.set(CHUNK + 1, about("w"));
        assert!(!facts.starts_with(&prefix));
        assert!(!prefix.starts_with(&facts), "a longer list is no prefix");
    }
}
