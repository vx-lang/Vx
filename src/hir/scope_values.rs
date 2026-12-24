//===- scope_values.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The values that the checker knows at compile time for the variables of one scope. Each `if`
// and `match` copies the values, and the join after the branches compares the copies. So the
// values are in shared shards, chosen by the hash of the name: a copy copies one pointer for
// each shard, a write copies only its shard, and two copies of a shard compare equal at the
// pointer. The number of shards grows with the number of values, so a shard stays small.
//
//===----------------------------------------------------------------------===//

use crate::hir::env::Value;
use crate::symbol::Symbol;
use rustc_hash::{FxHashMap, FxHasher};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// The mean number of values in a shard, at most, before the number of shards doubles.
const SHARD: usize = 32;

type Shard = FxHashMap<Symbol, Value>;

/// The known values of one scope. See the top of this file.
#[derive(Clone, Default)]
pub struct ScopeValues {
    /// No shards, or a power of two of them.
    shards: Vec<Arc<Shard>>,
    len: usize,
}

fn shard_of(name: &str, shards: usize) -> usize {
    let mut hasher = FxHasher::default();
    name.hash(&mut hasher);
    (hasher.finish() as usize) & (shards - 1)
}

impl ScopeValues {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn shard(&self, name: &str) -> Option<&Shard> {
        (!self.shards.is_empty()).then(|| &*self.shards[shard_of(name, self.shards.len())])
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.shard(name)?.get(name)
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// The value of `name`, to change. This copies its shard when another copy of the values
    /// shares the shard.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Value> {
        if !self.contains_key(name) {
            return None;
        }
        let at = shard_of(name, self.shards.len());
        Arc::make_mut(&mut self.shards[at]).get_mut(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Symbol, &Value)> {
        self.shards.iter().flat_map(|shard| shard.iter())
    }

    pub fn keys(&self) -> impl Iterator<Item = &Symbol> {
        self.iter().map(|(name, _)| name)
    }

    /// Sets the value of `name`. This copies its shard when another copy of the values shares
    /// the shard.
    pub fn insert(&mut self, name: Symbol, value: Value) {
        if !self.contains_key(&name) {
            if self.len >= SHARD * self.shards.len() {
                self.double_the_shards();
            }
            self.len += 1;
        }
        let at = shard_of(&name, self.shards.len());
        Arc::make_mut(&mut self.shards[at]).insert(name, value);
    }

    /// Removes the value of `name`. A shard without a value for `name` is not copied.
    pub fn remove(&mut self, name: &str) {
        if !self.contains_key(name) {
            return;
        }
        let at = shard_of(name, self.shards.len());
        Arc::make_mut(&mut self.shards[at]).remove(name);
        self.len -= 1;
    }

    fn double_the_shards(&mut self) {
        let count = (2 * self.shards.len()).max(1);
        let mut shards = vec![Shard::default(); count];
        for (name, value) in self.iter() {
            shards[shard_of(name, count)].insert(name.clone(), value.clone());
        }
        self.shards = shards.into_iter().map(Arc::new).collect();
    }

    /// Keeps only the values that `other` has too: the values that are the same after two
    /// branches. A shard that the two copies share is not visited.
    pub fn keep_the_values_of_both(&mut self, other: &ScopeValues) {
        if self.shards.len() != other.shards.len() {
            let mut kept = ScopeValues::default();
            for (name, value) in self.iter() {
                if other.get(name) == Some(value) {
                    kept.insert(name.clone(), value.clone());
                }
            }
            *self = kept;
            return;
        }
        for (mine, theirs) in self.shards.iter_mut().zip(&other.shards) {
            if Arc::ptr_eq(mine, theirs) {
                continue;
            }
            let before = mine.len();
            Arc::make_mut(mine).retain(|name, value| theirs.get(name) == Some(value));
            self.len -= before - mine.len();
        }
    }
}

#[cfg(test)]
impl ScopeValues {
    /// Whether the two copies share every shard.
    pub(crate) fn shares_every_shard_with(&self, other: &ScopeValues) -> bool {
        self.shards.len() == other.shards.len()
            && (self.shards.iter().zip(&other.shards)).all(|(a, b)| Arc::ptr_eq(a, b))
    }
}

impl std::fmt::Debug for ScopeValues {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: i64) -> ScopeValues {
        let mut values = ScopeValues::default();
        for i in 0..n {
            values.insert(format!("v{i}").into(), Value::Int(i));
        }
        values
    }

    #[test]
    fn the_values_stay_when_the_shards_double() {
        let mut values = values(10 * SHARD as i64);
        assert_eq!(values.len(), 10 * SHARD);
        assert!(values.shards.len() >= 8, "the shards doubled");
        assert_eq!(values.get("v123"), Some(&Value::Int(123)));
        values.insert("v123".into(), Value::Int(-1));
        values.remove("v7");
        values.remove("v7");
        assert_eq!(
            values.len(),
            10 * SHARD - 1,
            "v7 left, and v123 is still one name"
        );
        assert_eq!(values.get("v123"), Some(&Value::Int(-1)));
        assert_eq!(values.get("v7"), None);
        assert_eq!(values.iter().count(), values.len());
    }

    /// A change to a copy copies one shard, and leaves the original as it was.
    #[test]
    fn a_change_to_a_copy_leaves_the_original_and_the_other_shards() {
        let original = values(4 * SHARD as i64);
        let mut copy = original.clone();
        copy.insert("v5".into(), Value::Int(-5));
        copy.remove("no such name");

        assert_eq!(original.get("v5"), Some(&Value::Int(5)));
        let shared = (copy.shards.iter().zip(&original.shards))
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count();
        assert_eq!(
            shared,
            original.shards.len() - 1,
            "only the shard of v5 is new"
        );
    }

    #[test]
    fn the_join_keeps_the_values_that_both_branches_have() {
        let before = values(4 * SHARD as i64);
        let mut then = before.clone();
        then.insert("v1".into(), Value::Int(-1));
        then.insert("v2".into(), Value::Int(-2));
        let mut otherwise = before.clone();
        otherwise.insert("v2".into(), Value::Int(-2));
        otherwise.remove("v3");

        then.keep_the_values_of_both(&otherwise);
        assert_eq!(then.get("v1"), None, "two values for v1");
        assert_eq!(then.get("v2"), Some(&Value::Int(-2)), "one value for v2");
        assert_eq!(then.get("v3"), None, "no value for v3 in one branch");
        assert_eq!(then.get("v4"), Some(&Value::Int(4)), "no branch changed v4");
        assert_eq!(
            then.len(),
            4 * SHARD - 2,
            "the join counts the values it removed"
        );
    }
}
