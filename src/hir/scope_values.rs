//===- scope_values.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The values that the checker knows at compile time for the variables of one scope, by the ID
// of each variable. Each `if` and `match` copies the values, and the join after the branches
// compares the copies. So the values are in shared shards, chosen by the hash of the ID: a copy
// copies one pointer for each shard, a write copies only its shard, and two copies of a shard
// compare equal at the pointer. The number of shards grows with the number of values, so a
// shard stays small.
//
//===----------------------------------------------------------------------===//

use crate::hir::env::Value;
use crate::syntax::LocalId;
use rustc_hash::{FxHashMap, FxHasher};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// The mean number of values in a shard, at most, before the number of shards doubles.
const SHARD: usize = 32;

type Shard = FxHashMap<LocalId, Value>;

/// The known values of one scope. See the top of this file.
#[derive(Clone, Default)]
pub struct ScopeValues {
    /// No shards, or a power of two of them.
    shards: Vec<Arc<Shard>>,
    len: usize,
}

fn shard_of(local: LocalId, shards: usize) -> usize {
    let mut hasher = FxHasher::default();
    local.hash(&mut hasher);
    (hasher.finish() as usize) & (shards - 1)
}

impl ScopeValues {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn shard(&self, local: LocalId) -> Option<&Shard> {
        (!self.shards.is_empty()).then(|| &*self.shards[shard_of(local, self.shards.len())])
    }

    pub fn get(&self, local: LocalId) -> Option<&Value> {
        self.shard(local)?.get(&local)
    }

    pub fn contains_key(&self, local: LocalId) -> bool {
        self.get(local).is_some()
    }

    /// The value of `local`, to change. This copies its shard when another copy of the values
    /// shares the shard.
    pub fn get_mut(&mut self, local: LocalId) -> Option<&mut Value> {
        if !self.contains_key(local) {
            return None;
        }
        let at = shard_of(local, self.shards.len());
        Arc::make_mut(&mut self.shards[at]).get_mut(&local)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&LocalId, &Value)> {
        self.shards.iter().flat_map(|shard| shard.iter())
    }

    /// Sets the value of `local`. This copies its shard when another copy of the values shares
    /// the shard.
    pub fn insert(&mut self, local: LocalId, value: Value) {
        if !self.contains_key(local) {
            if self.len >= SHARD * self.shards.len() {
                self.double_the_shards();
            }
            self.len += 1;
        }
        let at = shard_of(local, self.shards.len());
        Arc::make_mut(&mut self.shards[at]).insert(local, value);
    }

    /// Removes the value of `local`. A shard without a value for `local` is not copied.
    pub fn remove(&mut self, local: LocalId) {
        if !self.contains_key(local) {
            return;
        }
        let at = shard_of(local, self.shards.len());
        Arc::make_mut(&mut self.shards[at]).remove(&local);
        self.len -= 1;
    }

    fn double_the_shards(&mut self) {
        let count = (2 * self.shards.len()).max(1);
        let mut shards = vec![Shard::default(); count];
        for (&local, value) in self.iter() {
            shards[shard_of(local, count)].insert(local, value.clone());
        }
        self.shards = shards.into_iter().map(Arc::new).collect();
    }

    /// Keeps only the values that `other` has too: the values that are the same after two
    /// branches. A shard that the two copies share is not visited.
    pub fn keep_the_values_of_both(&mut self, other: &ScopeValues) {
        if self.shards.len() != other.shards.len() {
            let mut kept = ScopeValues::default();
            for (&local, value) in self.iter() {
                if other.get(local) == Some(value) {
                    kept.insert(local, value.clone());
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
            Arc::make_mut(mine).retain(|local, value| theirs.get(local) == Some(value));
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

    fn id(i: u32) -> LocalId {
        LocalId(i)
    }

    fn values(n: u32) -> ScopeValues {
        let mut values = ScopeValues::default();
        for i in 0..n {
            values.insert(id(i), Value::Int(i64::from(i)));
        }
        values
    }

    #[test]
    fn the_values_stay_when_the_shards_double() {
        let mut values = values(10 * SHARD as u32);
        assert_eq!(values.len(), 10 * SHARD);
        assert!(values.shards.len() >= 8, "the shards doubled");
        assert_eq!(values.get(id(123)), Some(&Value::Int(123)));
        values.insert(id(123), Value::Int(-1));
        values.remove(id(7));
        values.remove(id(7));
        assert_eq!(
            values.len(),
            10 * SHARD - 1,
            "local 7 left, and local 123 is still one local"
        );
        assert_eq!(values.get(id(123)), Some(&Value::Int(-1)));
        assert_eq!(values.get(id(7)), None);
        assert_eq!(values.iter().count(), values.len());
    }

    /// A change to a copy copies one shard, and leaves the original as it was.
    #[test]
    fn a_change_to_a_copy_leaves_the_original_and_the_other_shards() {
        let original = values(4 * SHARD as u32);
        let mut copy = original.clone();
        copy.insert(id(5), Value::Int(-5));
        copy.remove(id(9999));

        assert_eq!(original.get(id(5)), Some(&Value::Int(5)));
        let shared = (copy.shards.iter().zip(&original.shards))
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count();
        assert_eq!(
            shared,
            original.shards.len() - 1,
            "only the shard of local 5 is new"
        );
    }

    #[test]
    fn the_join_keeps_the_values_that_both_branches_have() {
        let before = values(4 * SHARD as u32);
        let mut then = before.clone();
        then.insert(id(1), Value::Int(-1));
        then.insert(id(2), Value::Int(-2));
        let mut otherwise = before.clone();
        otherwise.insert(id(2), Value::Int(-2));
        otherwise.remove(id(3));

        then.keep_the_values_of_both(&otherwise);
        assert_eq!(then.get(id(1)), None, "two values for local 1");
        assert_eq!(
            then.get(id(2)),
            Some(&Value::Int(-2)),
            "one value for local 2"
        );
        assert_eq!(then.get(id(3)), None, "no value for local 3 in one branch");
        assert_eq!(
            then.get(id(4)),
            Some(&Value::Int(4)),
            "no branch changed local 4"
        );
        assert_eq!(
            then.len(),
            4 * SHARD - 2,
            "the join counts the values it removed"
        );
    }
}
