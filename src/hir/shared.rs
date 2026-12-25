//===- shared.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A set and a map that copies of the checker state share. A copy costs one count. A change
// first makes a separate copy of a table that is shared, and a call that changes nothing never
// does. The `Rc` is private, so the rest of the checker cannot skip that test.
//
//===----------------------------------------------------------------------===//

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::ops::Deref;
use std::rc::Rc;

/// A set that copies share until one of them changes.
#[derive(Clone, Debug)]
pub struct SharedSet<T>(Rc<HashSet<T>>);

impl<T> Default for SharedSet<T> {
    fn default() -> Self {
        Self(Rc::default())
    }
}

impl<T> From<HashSet<T>> for SharedSet<T> {
    fn from(set: HashSet<T>) -> Self {
        Self(Rc::new(set))
    }
}

impl<T> Deref for SharedSet<T> {
    type Target = HashSet<T>;

    fn deref(&self) -> &HashSet<T> {
        &self.0
    }
}

impl<T: Eq + Hash + Clone> SharedSet<T> {
    /// Whether the two sets are one table in memory.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// Adds `value`. Returns whether the set did not have it.
    pub fn insert(&mut self, value: T) -> bool {
        !self.0.contains(&value) && Rc::make_mut(&mut self.0).insert(value)
    }

    /// [`Self::insert`] for a borrowed value, which is copied only when the set does not have it.
    pub fn insert_ref<Q>(&mut self, value: &Q) -> bool
    where
        T: Borrow<Q>,
        Q: ?Sized + Eq + Hash + ToOwned<Owned = T>,
    {
        !self.0.contains(value) && Rc::make_mut(&mut self.0).insert(value.to_owned())
    }

    /// Removes `value`. Returns whether the set had it.
    pub fn remove<Q>(&mut self, value: &Q) -> bool
    where
        T: Borrow<Q>,
        Q: ?Sized + Eq + Hash,
    {
        self.0.contains(value) && Rc::make_mut(&mut self.0).remove(value)
    }

    /// Keeps only the values that `keep` accepts.
    pub fn retain(&mut self, keep: impl Fn(&T) -> bool) {
        if !self.0.iter().all(&keep) {
            Rc::make_mut(&mut self.0).retain(keep);
        }
    }

    /// Adds each value of `other`.
    pub fn union_with(&mut self, other: Self) {
        if self.ptr_eq(&other) || other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other;
        } else if !other.is_subset(self) {
            Rc::make_mut(&mut self.0).extend(other.iter().cloned());
        }
    }

    /// The set itself. This copies it only when it is shared.
    pub fn into_inner(self) -> HashSet<T> {
        Rc::unwrap_or_clone(self.0)
    }
}

/// A map that copies share until one of them changes.
#[derive(Clone, Debug)]
pub struct SharedMap<K, V>(Rc<HashMap<K, V>>);

impl<K, V> Default for SharedMap<K, V> {
    fn default() -> Self {
        Self(Rc::default())
    }
}

impl<K, V> Deref for SharedMap<K, V> {
    type Target = HashMap<K, V>;

    fn deref(&self) -> &HashMap<K, V> {
        &self.0
    }
}

impl<K: Eq + Hash + Clone, V: Clone> SharedMap<K, V> {
    /// Whether the two maps are one table in memory.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// Maps `key` to `value`.
    pub fn insert(&mut self, key: K, value: V)
    where
        V: PartialEq,
    {
        if self.0.get(&key) != Some(&value) {
            Rc::make_mut(&mut self.0).insert(key, value);
        }
    }

    /// [`Self::insert`] for a borrowed key, which is copied only when the map changes.
    pub fn insert_ref<Q>(&mut self, key: &Q, value: V)
    where
        K: Borrow<Q>,
        Q: ?Sized + Eq + Hash + ToOwned<Owned = K>,
        V: PartialEq,
    {
        if self.0.get(key) != Some(&value) {
            Rc::make_mut(&mut self.0).insert(key.to_owned(), value);
        }
    }

    /// Removes `key`. Returns the value that it had.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: ?Sized + Eq + Hash,
    {
        if !self.0.contains_key(key) {
            return None;
        }
        Rc::make_mut(&mut self.0).remove(key)
    }

    /// The map itself when no copy shares it, or else the shared map again.
    pub fn try_unwrap(self) -> Result<HashMap<K, V>, Self> {
        Rc::try_unwrap(self.0).map_err(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::hash::Hasher;

    fn set(names: &[&str]) -> SharedSet<String> {
        SharedSet::from(names.iter().map(|n| n.to_string()).collect::<HashSet<_>>())
    }

    fn map(entries: &[(&str, usize)]) -> SharedMap<String, usize> {
        let mut map = SharedMap::default();
        for (name, value) in entries {
            map.insert(name.to_string(), *value);
        }
        map
    }

    /// Runs `change` on a copy of `before`, and checks that the copy then has the names in
    /// `after`. The two sets stay one table exactly when `after` has the same names as `before`.
    fn check_set(before: &[&str], after: &[&str], change: impl FnOnce(&mut SharedSet<String>)) {
        let original = set(before);
        let mut copy = original.clone();
        change(&mut copy);
        assert_eq!(*copy, *set(after), "the copy after the change");
        assert_eq!(*original, *set(before), "the original must not change");
        assert_eq!(
            copy.ptr_eq(&original),
            *original == *set(after),
            "a set is copied when it changes, and only then"
        );
    }

    /// The same as `check_set`, for a map.
    fn check_map(
        before: &[(&str, usize)],
        after: &[(&str, usize)],
        change: impl FnOnce(&mut SharedMap<String, usize>),
    ) {
        let original = map(before);
        let mut copy = original.clone();
        change(&mut copy);
        assert_eq!(*copy, *map(after), "the copy after the change");
        assert_eq!(*original, *map(before), "the original must not change");
        assert_eq!(
            copy.ptr_eq(&original),
            *original == *map(after),
            "a map is copied when it changes, and only then"
        );
    }

    #[test]
    fn set_insert_copies_only_for_a_new_value() {
        check_set(&["a"], &["a"], |s| assert!(!s.insert("a".into())));
        check_set(&["a"], &["a", "b"], |s| assert!(s.insert("b".into())));
    }

    #[test]
    fn set_insert_ref_copies_only_for_a_new_value() {
        check_set(&["a"], &["a"], |s| assert!(!s.insert_ref("a")));
        check_set(&["a"], &["a", "b"], |s| assert!(s.insert_ref("b")));
    }

    #[test]
    fn set_remove_copies_only_when_the_set_has_the_value() {
        check_set(&["a"], &["a"], |s| assert!(!s.remove("b")));
        check_set(&["a", "b"], &["a"], |s| assert!(s.remove("b")));
    }

    #[test]
    fn set_retain_copies_only_when_a_value_goes() {
        check_set(&["a", "b"], &["a", "b"], |s| s.retain(|_| true));
        check_set(&["a", "b"], &["a"], |s| s.retain(|name| name == "a"));
    }

    #[test]
    fn set_union_copies_only_for_a_new_value() {
        check_set(&["a", "b"], &["a", "b"], |s| s.union_with(set(&["b"])));
        check_set(&["a"], &["a"], |s| s.union_with(set(&[])));
        check_set(&[], &[], |s| s.union_with(set(&[])));
        check_set(&["a"], &["a", "b"], |s| s.union_with(set(&["b"])));
    }

    #[test]
    fn an_empty_set_shares_the_other_set_after_a_union() {
        let other = set(&["a"]);
        let mut empty = set(&[]);
        empty.union_with(other.clone());
        assert!(empty.ptr_eq(&other));
    }

    /// A value that counts how many times a set hashes it.
    #[derive(Clone, PartialEq, Eq)]
    struct CountsHashes(Rc<Cell<usize>>);

    impl Hash for CountsHashes {
        fn hash<H: Hasher>(&self, _: &mut H) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn a_union_of_two_shared_copies_looks_at_no_value() {
        let hashes = Rc::new(Cell::new(0));
        let mut one = SharedSet::default();
        one.insert(CountsHashes(hashes.clone()));
        let two = one.clone();
        hashes.set(0);
        one.union_with(two);
        assert_eq!(hashes.get(), 0);
    }

    #[test]
    fn set_into_inner_leaves_a_shared_copy_as_it_was() {
        let original = set(&["a"]);
        let mut inner = original.clone().into_inner();
        inner.insert("b".into());
        assert_eq!(*original, *set(&["a"]));
        assert_eq!(inner, *set(&["a", "b"]));
    }

    #[test]
    fn set_into_inner_copies_only_when_shared() {
        thread_local! {
            static CLONES: Cell<usize> = const { Cell::new(0) };
        }
        #[derive(PartialEq, Eq, Hash)]
        struct CountsClones(u8);
        impl Clone for CountsClones {
            fn clone(&self) -> Self {
                CLONES.with(|n| n.set(n.get() + 1));
                Self(self.0)
            }
        }

        CLONES.with(|n| n.set(0));
        let mut unique = SharedSet::default();
        unique.insert(CountsClones(1));
        let inner = unique.into_inner();
        assert_eq!(inner.len(), 1);
        assert_eq!(
            CLONES.with(Cell::get),
            0,
            "an unshared set moves out without copying"
        );

        let mut shared = SharedSet::default();
        shared.insert(CountsClones(2));
        let other = shared.clone();
        let inner = shared.into_inner();
        assert_eq!(inner.len(), 1);
        assert_eq!(other.len(), 1);
        assert_eq!(
            CLONES.with(Cell::get),
            1,
            "a shared set copies its elements"
        );
    }

    #[test]
    fn map_insert_copies_only_for_a_new_key_or_value() {
        check_map(&[("a", 1)], &[("a", 1)], |m| m.insert("a".into(), 1));
        check_map(&[("a", 1)], &[("a", 2)], |m| m.insert("a".into(), 2));
        check_map(&[("a", 1)], &[("a", 1), ("b", 1)], |m| {
            m.insert("b".into(), 1)
        });
    }

    #[test]
    fn map_insert_ref_copies_only_for_a_new_key_or_value() {
        check_map(&[("a", 1)], &[("a", 1)], |m| m.insert_ref("a", 1));
        check_map(&[("a", 1)], &[("a", 2)], |m| m.insert_ref("a", 2));
        check_map(&[("a", 1)], &[("a", 1), ("b", 1)], |m| m.insert_ref("b", 1));
    }

    #[test]
    fn map_remove_copies_only_when_the_map_has_the_key() {
        check_map(&[("a", 1)], &[("a", 1)], |m| {
            assert_eq!(m.remove("b"), None)
        });
        check_map(&[("a", 1), ("b", 2)], &[("a", 1)], |m| {
            assert_eq!(m.remove("b"), Some(2))
        });
    }

    #[test]
    fn map_try_unwrap_gives_the_map_only_when_no_copy_shares_it() {
        let original = map(&[("a", 1)]);
        let copy = original.clone();
        let back = copy.try_unwrap().expect_err("two copies share the map");
        assert!(back.ptr_eq(&original));
        drop(back);
        let inner = original.try_unwrap().expect("no copy shares the map now");
        assert_eq!(inner, *map(&[("a", 1)]));
    }
}
