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
// Each list also has a lineage, so that two lists can tell how many first facts they share
// without a walk over the facts. See `Lineage`.
//
//===----------------------------------------------------------------------===//

use crate::hir::check_state::Fact;
use crate::symbol::Symbol;
use rustc_hash::FxHashMap;
use std::cell::Cell;
use std::rc::{Rc, Weak};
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
        match fact.vars() {
            Some(vars) => {
                for v in vars.iter() {
                    *self.names.entry(v.name.clone()).or_default() += 1;
                }
            }
            None => self.naming_every_variable += 1,
        }
    }

    fn uncount_names(&mut self, fact: &Fact) {
        match fact.vars() {
            Some(vars) => {
                for v in vars.iter() {
                    let count = self.names.get_mut(&v.name).expect("a counted name");
                    *count -= 1;
                    if *count == 0 {
                        self.names.remove(&v.name);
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

/// The number of earlier lineages that a lineage remembers.
const ANCESTORS: usize = 4;

/// A sequence of facts that each list of the lineage is a prefix of. A list of length `len` holds
/// the first `len` facts of the sequence. The sequence has `high_water` facts, and its first
/// `high_water` facts never change: a `push` past them only adds a fact. So a `push` at a shorter
/// length, or any other change, moves the list to a new lineage.
struct Lineage {
    high_water: Cell<usize>,
    /// Up to `ANCESTORS` earlier lineages `(weak, len)`: the first `len` facts of this lineage are
    /// the first `len` facts of that lineage. Keeping a `Weak` handle reserves its allocation
    /// address while referenced, so pointer identity never collides across reallocations.
    ancestors: [Option<(Weak<Lineage>, usize)>; ANCESTORS],
}

impl Lineage {
    fn new(high_water: usize, ancestors: [Option<(Weak<Lineage>, usize)>; ANCESTORS]) -> Self {
        Lineage {
            high_water: Cell::new(high_water),
            ancestors,
        }
    }

    /// The number of first facts that this lineage shares with the lineage at `target`, as far as
    /// it knows.
    fn shared_with_ptr(&self, target: *const Lineage) -> Option<usize> {
        if std::ptr::eq(self, target) {
            return Some(usize::MAX);
        }
        self.ancestors
            .iter()
            .flatten()
            .find(|(weak, _)| std::ptr::eq(weak.as_ptr(), target))
            .map(|(_, len)| *len)
    }
}

impl Default for Lineage {
    fn default() -> Self {
        Lineage::new(0, [const { None }; ANCESTORS])
    }
}

/// The prover's facts, in order. See the top of this file.
#[derive(Clone, Default)]
pub struct FactList {
    /// Each chunk but the last one holds `CHUNK` facts.
    chunks: Vec<Arc<Chunk>>,
    len: usize,
    lineage: Rc<Lineage>,
}

impl FactList {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn push(&mut self, fact: Fact) {
        if self.lineage.high_water.get() == self.len {
            self.lineage.high_water.set(self.len + 1);
        } else {
            self.fork_at(self.len, self.len + 1);
        }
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
        self.fork_at(at, self.len);
    }

    /// Moves the list to a new lineage whose sequence is the list. Only the first `valid_prefix`
    /// facts are still the facts of the old lineage.
    fn fork_at(&mut self, valid_prefix: usize, high_water: usize) {
        let old = &self.lineage;
        let mut ancestors: [Option<(Weak<Lineage>, usize)>; ANCESTORS] =
            [const { None }; ANCESTORS];
        ancestors[0] = Some((Rc::downgrade(old), valid_prefix));
        for (slot, anc) in ancestors[1..].iter_mut().zip(&old.ancestors) {
            if let Some((weak, len)) = anc {
                *slot = Some((weak.clone(), (*len).min(valid_prefix)));
            }
        }
        self.lineage = Rc::new(Lineage::new(high_water, ancestors));
    }

    /// A number `k` such that the first `k` facts of `self` and of `other` are equal. It is
    /// often the whole shared prefix, but it can be less. Two lists of one lineage, or of
    /// lineages that remember each other, give it without a walk over the facts.
    pub fn shared_prefix_len(&self, other: &FactList) -> usize {
        if let Some(known) = self.shared_prefix_by_lineage(other) {
            return known;
        }
        // No lineage in common: compare the facts. A shared chunk compares equal at its pointer.
        let shorter = self.len.min(other.len);
        let mut at = 0;
        for (x, y) in self.chunks.iter().zip(&other.chunks) {
            let same = match Arc::ptr_eq(x, y) {
                true => x.facts.len(),
                false => (x.facts.iter().zip(&y.facts))
                    .take_while(|(f, g)| f == g)
                    .count(),
            };
            at += same;
            // Each chunk but the last one is full.
            if same < CHUNK {
                break;
            }
        }
        at.min(shorter)
    }

    /// `shared_prefix_len` from the lineages alone, when the two lists have a lineage in common.
    fn shared_prefix_by_lineage(&self, other: &FactList) -> Option<usize> {
        let (a, b) = (&self.lineage, &other.lineage);
        let known = a
            .shared_with_ptr(Rc::as_ptr(b))
            .or_else(|| b.shared_with_ptr(Rc::as_ptr(a)))
            .or_else(|| {
                a.ancestors
                    .iter()
                    .flatten()
                    .filter_map(|(weak, len)| Some((*len).min(b.shared_with_ptr(weak.as_ptr())?)))
                    .max()
            })?;
        Some(known.min(self.len).min(other.len))
    }

    /// Whether `self` and `other` currently share one lineage.
    pub fn same_lineage(&self, other: &FactList) -> bool {
        Rc::ptr_eq(&self.lineage, &other.lineage)
    }

    /// Brings `self` to `src`, keeping the full chunks inside the first `keep` facts that the two
    /// lists already share.
    pub fn sync_from(&mut self, src: &FactList, keep: usize) {
        assert!(keep <= self.len && keep <= src.len);
        let shared_full_chunks = keep / CHUNK;
        self.chunks.truncate(shared_full_chunks);
        self.chunks
            .extend(src.chunks[shared_full_chunks..].iter().cloned());
        self.len = src.len;
        self.lineage = src.lineage.clone();
    }

    /// The variables in `candidates` that at least one fact names. Uses chunk name tables to skip
    /// chunks that do not name any remaining candidate, and walks expressions only for facts
    /// without a variable list.
    pub(crate) fn vars_present(
        &self,
        candidates: &std::collections::HashSet<crate::hir::prover::Var>,
    ) -> std::collections::HashSet<crate::hir::prover::Var> {
        let mut found = std::collections::HashSet::new();
        if candidates.is_empty() || self.chunks.is_empty() {
            return found;
        }
        let mut remaining_set: rustc_hash::FxHashSet<&crate::hir::prover::Var> =
            candidates.iter().collect();
        let mut remaining_by_name: rustc_hash::FxHashMap<&str, usize> = Default::default();
        for var in candidates {
            *remaining_by_name.entry(var.name.as_ref()).or_default() += 1;
        }
        let mut remaining_names: Vec<&str> = remaining_by_name.keys().copied().collect();
        let mark_found =
            |var: &crate::hir::prover::Var,
             remaining_set: &mut rustc_hash::FxHashSet<&crate::hir::prover::Var>,
             remaining_by_name: &mut rustc_hash::FxHashMap<&str, usize>,
             found: &mut std::collections::HashSet<crate::hir::prover::Var>| {
                if let Some(cand) = remaining_set.take(var) {
                    found.insert(cand.clone());
                    let count = remaining_by_name
                        .get_mut(cand.name.as_ref())
                        .expect("each remaining variable is counted by name");
                    *count -= 1;
                    if *count == 0 {
                        remaining_by_name.remove(cand.name.as_ref());
                    }
                }
            };
        for chunk in &self.chunks {
            let mut may_match = false;
            if !chunk.names.is_empty() {
                if remaining_by_name.len() <= chunk.names.capacity() {
                    if remaining_names.len() > 2 * remaining_by_name.len() {
                        remaining_names.retain(|name| remaining_by_name.contains_key(name));
                    }
                    let mut i = 0;
                    while i < remaining_names.len() {
                        let name = remaining_names[i];
                        if !remaining_by_name.contains_key(name) {
                            remaining_names.swap_remove(i);
                            continue;
                        }
                        if chunk.names.contains_key(name) {
                            may_match = true;
                            break;
                        }
                        i += 1;
                    }
                } else {
                    may_match = chunk
                        .names
                        .keys()
                        .any(|name| remaining_by_name.contains_key(name.as_ref()));
                }
            }
            if may_match {
                for fact in &chunk.facts {
                    if let Some(vars) = fact.vars() {
                        for var in vars {
                            mark_found(var, &mut remaining_set, &mut remaining_by_name, &mut found);
                        }
                        if remaining_set.is_empty() {
                            return found;
                        }
                    }
                }
            }
            if chunk.naming_every_variable > 0 {
                for fact in &chunk.facts {
                    if fact.vars().is_none() {
                        crate::syntax::visit_expr(fact, &mut |e| {
                            if let crate::syntax::Expr::Identifier(id) = e {
                                let var = crate::hir::prover::Var::of(id);
                                mark_found(
                                    &var,
                                    &mut remaining_set,
                                    &mut remaining_by_name,
                                    &mut found,
                                );
                            }
                        });
                        if remaining_set.is_empty() {
                            return found;
                        }
                    }
                }
            }
        }
        found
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
        self.lineage = Rc::default();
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
        let mut first_changed = None;
        for (c, chunk) in self.chunks.iter_mut().enumerate() {
            if !visit(chunk) {
                continue;
            }
            let changes: Vec<(usize, Fact)> = (chunk.facts.iter().enumerate())
                .filter_map(|(at, fact)| Some((at, change(fact)?)))
                .collect();
            let Some((first, _)) = changes.first() else {
                continue;
            };
            first_changed.get_or_insert(c * CHUNK + first);
            let chunk = Arc::make_mut(chunk);
            for (at, fact) in changes {
                chunk.replace(at, fact);
            }
        }
        if let Some(at) = first_changed {
            self.fork_at(at, self.len);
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
        let name = |fact: &Fact| fact.vars().expect("a name")[0].name.to_string();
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

    /// The number of first facts that are equal in `a` and `b`, by a walk over the facts.
    fn true_shared_prefix(a: &FactList, b: &FactList) -> usize {
        a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
    }

    /// The prover's cache keeps a copy of the facts, and the checker then changes them as a
    /// loop, a branch and an assignment do. Each time, the lineages alone give the whole prefix
    /// that the copy still shares.
    #[test]
    fn the_lineage_gives_the_shared_prefix_after_a_loop_a_branch_and_an_assignment() {
        let mut facts = list(100);
        let check = |facts: &FactList, cached: &FactList, want: usize| {
            assert_eq!(true_shared_prefix(facts, cached), want);
            assert_eq!(facts.shared_prefix_by_lineage(cached), Some(want));
            assert_eq!(cached.shared_prefix_by_lineage(facts), Some(want));
        };

        // A loop body adds facts, and its end takes them away and adds the facts after the loop.
        let before_loop = facts.clone();
        facts.extend((0..5).map(|i| about(&format!("body{i}"))));
        let cached = facts.clone();
        check(&facts, &cached, 105);
        facts.truncate(before_loop.len());
        facts.push(about("after the loop"));
        check(&facts, &cached, 100);

        // Each branch of an `if` adds a fact to its own copy.
        let cached = facts.clone();
        let mut then_branch = facts.clone();
        let mut else_branch = facts.clone();
        then_branch.push(about("c"));
        else_branch.push(about("not c"));
        check(&then_branch, &cached, 101);
        check(&else_branch, &cached, 101);
        check(&then_branch, &else_branch, 101);

        // An assignment changes the facts that name the variable.
        let mut facts = then_branch;
        let cached = facts.clone();
        facts.rewrite_naming("v50", |fact| fact.mentions("v50").then(|| about("w")));
        check(&facts, &cached, 50);
        facts.set(10, about("w"));
        check(&facts, &cached, 10);

        // Sibling forks still find their shared prefix through a weak ancestor after the parent
        // list is dropped.
        let mut left = facts.clone();
        let mut right = facts.clone();
        left.set(40, about("left"));
        right.set(60, about("right"));
        drop(facts);
        drop(cached);
        check(&left, &right, 40);

        // A rewrite that changes nothing keeps the lineage.
        let mut facts = left;
        let cached = facts.clone();
        facts.rewrite_naming("v20", |_| None);
        assert!(Rc::ptr_eq(&facts.lineage, &cached.lineage));
    }

    /// Lists with no lineage in common still compare by their facts.
    #[test]
    fn lists_with_no_lineage_in_common_compare_their_facts() {
        let a = list(2 * CHUNK + 5);
        let mut b = list(2 * CHUNK + 5);
        assert_eq!(a.shared_prefix_by_lineage(&b), None);
        assert_eq!(a.shared_prefix_len(&b), 2 * CHUNK + 5);
        b.set(CHUNK + 3, about("w"));
        assert_eq!(a.shared_prefix_len(&b), CHUNK + 3);
        assert_eq!(a.shared_prefix_len(&FactList::default()), 0);
    }

    /// A small random number generator, so that each run makes the same changes.
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    /// Random changes to copies of one list never make `shared_prefix_len` give more than the
    /// equal first facts of two lists.
    #[test]
    fn the_shared_prefix_is_never_too_long_after_random_changes() {
        for seed in 1..=6u64 {
            let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut lists = vec![list(40)];
            for step in 0..400 {
                let at = random.below(lists.len());
                let new_fact = about(&format!("v{}", random.below(6)));
                let len = lists[at].len();
                match random.below(9) {
                    0 | 1 if lists.len() < 10 => lists.push(lists[at].clone()),
                    0..=2 => lists[at].push(new_fact),
                    3 => {
                        lists[at].pop();
                    }
                    4 => lists[at].truncate(random.below(len + 1)),
                    5 if len > 0 => lists[at].set(random.below(len), new_fact),
                    6 => {
                        let name = format!("v{}", random.below(6));
                        let mut changes = 0;
                        lists[at].rewrite_naming(&name, |f| {
                            changes += 1;
                            (f.mentions(&name) && changes % 2 == 0).then(|| about("w"))
                        });
                    }
                    7 if len > 0 && lists.len() < 10 => {
                        let tail = lists[at].split_off(random.below(len));
                        lists.push(tail);
                    }
                    8 => lists[at].clear(),
                    _ => lists[at].extend((0..CHUNK).map(|_| about("x"))),
                }
                for a in &lists {
                    for b in &lists {
                        let k = a.shared_prefix_len(b);
                        assert!(
                            k <= true_shared_prefix(a, b),
                            "seed {seed}, step {step}: {k} first facts of {} and {}",
                            a.len(),
                            b.len()
                        );
                    }
                }
            }
        }
    }

    /// `sync_from` keeps the unchanged first chunks and matches the source list and lineage.
    #[test]
    fn sync_from_keeps_shared_full_chunks_and_matches_source() {
        let mut src = list(2 * CHUNK + 5);
        let mut dst = src.clone();
        src.set(2 * CHUNK + 1, about("w"));
        src.push(about("z"));
        let keep = dst.shared_prefix_len(&src);
        assert_eq!(keep, 2 * CHUNK + 1);
        dst.sync_from(&src, keep);
        assert_eq!(names(&dst), names(&src));
        assert!(Arc::ptr_eq(&dst.chunks[0], &src.chunks[0]));
        assert!(Arc::ptr_eq(&dst.chunks[1], &src.chunks[1]));
        assert!(Rc::ptr_eq(&dst.lineage, &src.lineage));
    }

    /// `vars_present` handles empty sets, small candidate sets, large batched candidate sets,
    /// distinct locals with one name, facts without a variable list, and removed facts.
    #[test]
    fn vars_present_handles_small_batched_shadowed_and_unnamed_facts() {
        use crate::hir::prover::Var;
        use crate::syntax::LocalId;
        use std::collections::HashSet;

        let var = |name: &str, local: Option<u32>| Var {
            name: name.into(),
            local: local.map(LocalId),
        };
        let about_local = |name: &str, local: u32| {
            Fact::new(Expr::Identifier(IdentifierExpr {
                local: Some(LocalId(local)),
                name: name.into(),
                span: Span::default(),
            }))
        };

        let mut facts = FactList::default();
        // First chunk has 32 distinct names, so a small query probes `chunk.names` directly.
        for i in 0..CHUNK {
            facts.push(about(&format!("c0_{i}")));
        }
        // Remaining chunks each have 1 name, so a large query takes the batched chunk-keys path.
        for i in 0..64 {
            for _ in 0..CHUNK {
                facts.push(about(&format!("u_{i}")));
            }
        }
        // Two locals with one name: only local 10 is in facts.
        facts.push(about_local("shadow", 10));
        // A fact whose expression shape has `vars() == None` falls back to visiting its AST.
        let unnamed = Fact::new(Expr::Array(crate::syntax::ArrayExpr::new(
            vec![Expr::Identifier(IdentifierExpr {
                local: Some(LocalId(77)),
                name: "in_array".into(),
                span: Span::default(),
            })],
            Span::default(),
        )));
        assert!(unnamed.vars().is_none());
        facts.push(unnamed);

        // Empty query.
        assert!(facts.vars_present(&HashSet::new()).is_empty());

        // Small candidate set: exercises the per-candidate probe path and distinguishes locals
        // sharing a name (`shadow@10` present, `shadow@11` absent).
        let small: HashSet<Var> = [
            var("c0_3", None),
            var("u_40", None),
            var("shadow", Some(10)),
            var("shadow", Some(11)),
            var("in_array", Some(77)),
            var("in_array", Some(78)),
            var("missing", None),
        ]
        .into_iter()
        .collect();
        let small_expected: HashSet<Var> = [
            var("c0_3", None),
            var("u_40", None),
            var("shadow", Some(10)),
            var("in_array", Some(77)),
        ]
        .into_iter()
        .collect();
        assert_eq!(facts.vars_present(&small), small_expected);

        // Large candidate set: stays above per-chunk capacity to exercise the batched
        // `chunk.names.keys()` path across all single-name chunks.
        let mut large: HashSet<Var> = (0..200).map(|i| var(&format!("arg_{i}"), None)).collect();
        for i in 0..CHUNK {
            large.insert(var(&format!("c0_{i}"), None));
        }
        large.insert(var("u_63", None));
        large.insert(var("in_array", Some(77)));
        let mut large_expected: HashSet<Var> =
            (0..CHUNK).map(|i| var(&format!("c0_{i}"), None)).collect();
        large_expected.insert(var("u_63", None));
        large_expected.insert(var("in_array", Some(77)));
        assert_eq!(facts.vars_present(&large), large_expected);

        // Candidate set that starts above single-name chunk capacity and shrinks below it,
        // exercising compaction of `remaining_names` when switching back to the probe path.
        let mut shrinking: HashSet<Var> = (0..16).map(|i| var(&format!("u_{i}"), None)).collect();
        shrinking.insert(var("u_63", None));
        shrinking.insert(var("tail_missing", None));
        let mut shrinking_expected: HashSet<Var> =
            (0..16).map(|i| var(&format!("u_{i}"), None)).collect();
        shrinking_expected.insert(var("u_63", None));
        assert_eq!(facts.vars_present(&shrinking), shrinking_expected);

        // Removing a fact drops its variable from future queries.
        facts.set(3, about("replaced"));
        let check_removed: HashSet<Var> = [var("c0_3", None), var("replaced", None)]
            .into_iter()
            .collect();
        let removed_expected: HashSet<Var> = [var("replaced", None)].into_iter().collect();
        assert_eq!(facts.vars_present(&check_removed), removed_expected);
    }
}
