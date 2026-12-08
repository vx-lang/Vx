//===- bit_vec.rs - Vx Compiler --------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements `BitVec`, a growable list of bools that keeps one bit for
// each item, 64 items in each `u64` word.
//
//===----------------------------------------------------------------------===//

use std::fmt;
use std::ops::{BitAnd, BitOr, Not};

const WORD_BITS: usize = u64::BITS as usize;

/// A growable list of bools with one bit for each item.
///
/// Item `i` is bit `i % 64` of word `i / 64`. The vector has exactly `len.div_ceil(64)` words,
/// and the bits after `len` in the last word are zero. So two vectors with the same items have
/// the same words, and the derived `PartialEq` and `Hash` compare the items.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct BitVec {
    words: Vec<u64>,
    len: usize,
}

impl BitVec {
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes a vector of `len` items, all equal to `value`.
    pub fn with_len(len: usize, value: bool) -> Self {
        let word = if value { u64::MAX } else { 0 };
        let mut bits = Self {
            words: vec![word; len.div_ceil(WORD_BITS)],
            len,
        };
        bits.clear_unused_bits();
        bits
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn push(&mut self, bit: bool) {
        if self.len.is_multiple_of(WORD_BITS) {
            self.words.push(0);
        }
        self.len += 1;
        // The bits after the old length are zero, so only a `true` needs a write.
        if bit {
            self.set(self.len - 1);
        }
    }

    /// Removes the last item and returns it, or returns `None` if the vector is empty.
    pub fn pop(&mut self) -> Option<bool> {
        let last = self.len.checked_sub(1)?;
        let bit = self.get(last);
        self.reset(last);
        self.len = last;
        if self.len.is_multiple_of(WORD_BITS) {
            self.words.pop();
        }
        Some(bit)
    }

    /// Returns item `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not less than `len()`.
    pub fn get(&self, i: usize) -> bool {
        assert!(
            i < self.len,
            "bit {i} is out of range for a BitVec of length {}",
            self.len
        );
        self.words[i / WORD_BITS] & (1 << (i % WORD_BITS)) != 0
    }

    /// Sets item `i` to `true`.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not less than `len()`.
    pub fn set(&mut self, i: usize) {
        let (word, mask) = self.word_and_mask(i);
        *word |= mask;
    }

    /// Sets item `i` to `false`.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not less than `len()`.
    pub fn reset(&mut self, i: usize) {
        let (word, mask) = self.word_and_mask(i);
        *word &= !mask;
    }

    /// Returns the word that holds item `i`, and the mask of the item's bit in that word.
    fn word_and_mask(&mut self, i: usize) -> (&mut u64, u64) {
        assert!(
            i < self.len,
            "bit {i} is out of range for a BitVec of length {}",
            self.len
        );
        (&mut self.words[i / WORD_BITS], 1 << (i % WORD_BITS))
    }

    pub fn iter(&self) -> Iter<'_> {
        Iter {
            bits: self,
            next: 0,
        }
    }

    /// Returns the number of items that are `true`.
    pub fn count_ones(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Applies `f` to each pair of words of two vectors of the same length. `op` names the
    /// operator in the panic message.
    fn zip_words(&self, other: &Self, op: &str, f: impl Fn(u64, u64) -> u64) -> Self {
        assert_eq!(
            self.len, other.len,
            "`{op}` of two BitVecs of different lengths: {} and {}",
            self.len, other.len
        );
        let words = self
            .words
            .iter()
            .zip(&other.words)
            .map(|(&a, &b)| f(a, b))
            .collect();
        Self {
            words,
            len: self.len,
        }
    }

    /// Sets the bits after `len` in the last word to zero.
    fn clear_unused_bits(&mut self) {
        let used = self.len % WORD_BITS;
        if used != 0 {
            let last = self
                .words
                .last_mut()
                .expect("a BitVec with items has a word");
            *last &= (1 << used) - 1;
        }
    }
}

/// Prints the items as a list of bools, the same as `Vec<bool>` does.
impl fmt::Debug for BitVec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl FromIterator<bool> for BitVec {
    fn from_iter<I: IntoIterator<Item = bool>>(iter: I) -> Self {
        let mut bits = Self::new();
        for bit in iter {
            bits.push(bit);
        }
        bits
    }
}

/// # Panics
///
/// Panics if the two vectors have different lengths.
impl BitAnd for &BitVec {
    type Output = BitVec;

    fn bitand(self, other: &BitVec) -> BitVec {
        self.zip_words(other, "&", |a, b| a & b)
    }
}

/// # Panics
///
/// Panics if the two vectors have different lengths.
impl BitOr for &BitVec {
    type Output = BitVec;

    fn bitor(self, other: &BitVec) -> BitVec {
        self.zip_words(other, "|", |a, b| a | b)
    }
}

impl Not for &BitVec {
    type Output = BitVec;

    fn not(self) -> BitVec {
        let mut bits = BitVec {
            words: self.words.iter().map(|word| !word).collect(),
            len: self.len,
        };
        bits.clear_unused_bits();
        bits
    }
}

/// Gives the items of a [`BitVec`] in order, as bools.
#[derive(Clone, Debug)]
pub struct Iter<'a> {
    bits: &'a BitVec,
    next: usize,
}

impl Iterator for Iter<'_> {
    type Item = bool;

    fn next(&mut self) -> Option<bool> {
        if self.next == self.bits.len {
            return None;
        }
        self.next += 1;
        Some(self.bits.get(self.next - 1))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.bits.len - self.next;
        (left, Some(left))
    }
}

impl ExactSizeIterator for Iter<'_> {}

impl<'a> IntoIterator for &'a BitVec {
    type Item = bool;
    type IntoIter = Iter<'a>;

    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Lengths around the word boundaries, and one length that is not near a boundary.
    const LENGTHS: [usize; 9] = [0, 1, 63, 64, 65, 127, 128, 129, 200];

    /// Checks the two facts that `PartialEq`, `Hash` and `count_ones` need: the vector has
    /// one word for each started group of 64 items, and the bits after `len` are zero.
    fn assert_words_are_exact(bits: &BitVec) {
        assert_eq!(
            bits.words.len(),
            bits.len.div_ceil(WORD_BITS),
            "word count for length {}",
            bits.len
        );
        if let Some(last) = bits.words.last() {
            let used = bits.len % WORD_BITS;
            if used != 0 {
                assert_eq!(
                    last >> used,
                    0,
                    "bits after length {} are not zero",
                    bits.len
                );
            }
        }
    }

    /// Checks that `bits` holds the items of `model`. It reads them with `len`, `get`, `iter`,
    /// `count_ones` and `==`.
    fn assert_same_items(bits: &BitVec, model: &[bool]) {
        assert_words_are_exact(bits);
        assert_eq!(bits.len(), model.len());
        assert_eq!(bits.is_empty(), model.is_empty());
        for (i, &want) in model.iter().enumerate() {
            assert_eq!(bits.get(i), want, "item {i} of {}", model.len());
        }
        assert_eq!(bits.iter().collect::<Vec<_>>(), model);
        assert_eq!(bits.iter().len(), model.len());
        assert_eq!(bits.count_ones(), model.iter().filter(|&&b| b).count());
        assert_eq!(*bits, model.iter().copied().collect::<BitVec>());
    }

    /// Item `i` of this pattern is true when `i` is a multiple of 3, so every word holds
    /// both values and a shift by one bit gives a different word.
    fn pattern(len: usize) -> Vec<bool> {
        (0..len).map(|i| i % 3 == 0).collect()
    }

    #[test]
    fn with_len_fills_every_item_and_no_bit_after_the_end() {
        for len in LENGTHS {
            for value in [false, true] {
                assert_same_items(&BitVec::with_len(len, value), &vec![value; len]);
            }
        }
    }

    #[test]
    fn push_then_pop_gives_the_items_back_in_reverse_order() {
        let model = pattern(200);
        let mut bits = BitVec::new();
        for (i, &bit) in model.iter().enumerate() {
            bits.push(bit);
            assert_same_items(&bits, &model[..=i]);
        }
        for i in (0..model.len()).rev() {
            assert_eq!(bits.pop(), Some(model[i]), "pop at length {}", i + 1);
            assert_same_items(&bits, &model[..i]);
        }
        assert_eq!(bits.pop(), None);
    }

    /// A pop must clear the bit it removes. Otherwise a later push of `false` gives back the
    /// old `true`.
    #[test]
    fn push_after_pop_does_not_see_the_popped_bit() {
        for len in LENGTHS.into_iter().filter(|&len| len > 0) {
            let mut bits = BitVec::with_len(len, true);
            bits.pop();
            bits.push(false);
            let mut model = vec![true; len];
            model[len - 1] = false;
            assert_same_items(&bits, &model);
        }
    }

    /// A vector made by pushes and pops is equal to one made in one step, and has the same hash.
    #[test]
    fn vectors_with_the_same_items_are_equal_however_they_were_made() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let hash = |bits: &BitVec| {
            let mut hasher = DefaultHasher::new();
            bits.hash(&mut hasher);
            hasher.finish()
        };
        for len in LENGTHS {
            let mut grown = BitVec::with_len(len, true);
            grown.push(true);
            grown.pop();
            let direct = BitVec::with_len(len, true);
            assert_eq!(grown, direct, "length {len}");
            assert_eq!(hash(&grown), hash(&direct), "length {len}");
        }
        assert_ne!(BitVec::with_len(64, false), BitVec::with_len(65, false));
    }

    #[test]
    fn set_and_reset_change_only_the_item_they_name() {
        let mut model = pattern(130);
        let mut bits: BitVec = model.iter().copied().collect();
        for i in [0, 1, 62, 63, 64, 65, 127, 128, 129] {
            for value in [true, true, false, false, true] {
                if value {
                    bits.set(i);
                } else {
                    bits.reset(i);
                }
                model[i] = value;
                assert_same_items(&bits, &model);
            }
        }
    }

    #[test]
    fn not_flips_every_item_and_no_bit_after_the_end() {
        for len in LENGTHS {
            let model = pattern(len);
            let bits: BitVec = model.iter().copied().collect();
            let flipped: Vec<bool> = model.iter().map(|&b| !b).collect();
            assert_same_items(&!&bits, &flipped);
            assert_same_items(&!&!&bits, &model);
        }
    }

    #[test]
    fn and_or_combine_the_items_at_the_same_index() {
        for len in LENGTHS {
            let a = pattern(len);
            let b: Vec<bool> = (0..len).map(|i| i % 2 == 0).collect();
            let a_bits: BitVec = a.iter().copied().collect();
            let b_bits: BitVec = b.iter().copied().collect();
            let and: Vec<bool> = a.iter().zip(&b).map(|(&x, &y)| x && y).collect();
            let or: Vec<bool> = a.iter().zip(&b).map(|(&x, &y)| x || y).collect();
            assert_same_items(&(&a_bits & &b_bits), &and);
            assert_same_items(&(&a_bits | &b_bits), &or);
        }
    }

    #[test]
    fn debug_prints_the_items_like_a_vec_of_bools() {
        let model = pattern(70);
        let bits: BitVec = model.iter().copied().collect();
        assert_eq!(format!("{bits:?}"), format!("{model:?}"));
    }

    #[test]
    #[should_panic(expected = "bit 65 is out of range for a BitVec of length 65")]
    fn get_at_the_length_panics() {
        BitVec::with_len(65, true).get(65);
    }

    /// The last word has room for 128 items, but only 65 of them are in the vector.
    #[test]
    #[should_panic(expected = "bit 100 is out of range for a BitVec of length 65")]
    fn set_after_the_length_in_the_last_word_panics() {
        BitVec::with_len(65, false).set(100);
    }

    /// The last word has room for 128 items, but only 65 of them are in the vector.
    #[test]
    #[should_panic(expected = "bit 100 is out of range for a BitVec of length 65")]
    fn reset_after_the_length_in_the_last_word_panics() {
        BitVec::with_len(65, true).reset(100);
    }

    #[test]
    #[should_panic(expected = "`&` of two BitVecs of different lengths: 64 and 65")]
    fn and_of_different_lengths_panics() {
        let _ = &BitVec::with_len(64, true) & &BitVec::with_len(65, true);
    }

    #[test]
    #[should_panic(expected = "`|` of two BitVecs of different lengths: 65 and 64")]
    fn or_of_different_lengths_panics() {
        let _ = &BitVec::with_len(65, true) | &BitVec::with_len(64, true);
    }

    #[derive(Clone, Debug)]
    enum Step {
        Push(bool),
        Pop,
        Set(usize),
        Reset(usize),
        Not,
        And(Vec<bool>),
        Or(Vec<bool>),
    }

    /// The longest vector a run can make: the start length plus one push for each step.
    const MAX_LEN: usize = 200 + 300;

    /// The steps of one run. The run turns the index of `Set` and `Reset` into one in range. `And` and
    /// `Or` use the first `len()` of their bools.
    fn steps() -> impl Strategy<Value = Vec<Step>> {
        let step = prop_oneof![
            4 => any::<bool>().prop_map(Step::Push),
            2 => Just(Step::Pop),
            1 => any::<usize>().prop_map(Step::Set),
            1 => any::<usize>().prop_map(Step::Reset),
            1 => Just(Step::Not),
            1 => prop::collection::vec(any::<bool>(), MAX_LEN).prop_map(Step::And),
            1 => prop::collection::vec(any::<bool>(), MAX_LEN).prop_map(Step::Or),
        ];
        prop::collection::vec(step, 0..300)
    }

    proptest! {
        /// Runs random steps on a `BitVec` and a `Vec<bool>`, and checks after each step that
        /// they hold the same items.
        #[test]
        fn random_steps_keep_the_same_items_as_a_vec_of_bools(
            start_len in 0..200usize,
            start_value: bool,
            steps in steps(),
        ) {
            let mut bits = BitVec::with_len(start_len, start_value);
            let mut model = vec![start_value; start_len];
            for step in steps {
                match step {
                    Step::Push(bit) => {
                        bits.push(bit);
                        model.push(bit);
                    }
                    Step::Pop => prop_assert_eq!(bits.pop(), model.pop()),
                    Step::Set(i) => {
                        if !model.is_empty() {
                            let i = i % model.len();
                            bits.set(i);
                            model[i] = true;
                        }
                    }
                    Step::Reset(i) => {
                        if !model.is_empty() {
                            let i = i % model.len();
                            bits.reset(i);
                            model[i] = false;
                        }
                    }
                    Step::Not => {
                        bits = !&bits;
                        model.iter_mut().for_each(|b| *b = !*b);
                    }
                    Step::And(other) => {
                        let other = &other[..model.len()];
                        let other_bits: BitVec = other.iter().copied().collect();
                        bits = &bits & &other_bits;
                        model.iter_mut().zip(other).for_each(|(b, &o)| *b = *b && o);
                    }
                    Step::Or(other) => {
                        let other = &other[..model.len()];
                        let other_bits: BitVec = other.iter().copied().collect();
                        bits = &bits | &other_bits;
                        model.iter_mut().zip(other).for_each(|(b, &o)| *b = *b || o);
                    }
                }
                assert_same_items(&bits, &model);
            }
        }
    }
}
