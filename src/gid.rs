//===- gid.rs - Vx Compiler ------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements Global Identifiers (GIDs) and architectural metadata.
// It defines the core `TypeId` structure and the bit-packing logic used to encode
// type information, lifetimes, mutability, and hardware topology targets directly
// into lightweight 64-bit integers.
//
//===----------------------------------------------------------------------===//
use bytemuck::{Pod, Zeroable};

// Architectural Masks
pub const ESCAPE_HATCH_MASK: u64 = 1 << 63;
pub const INDEX_MASK: u64 = !ESCAPE_HATCH_MASK;

// Bitmask Constants for Word 3
const VISIBILITY_MASK: u64 = 0xF000_0000_0000_0000;

// Fast Param Constants. Each 16-bit slot is [region:12][variance:3][reserved:1]. The reserved top
// bit keeps the *4th* param's slot from touching word-2 bit 63 (`ESCAPE_HATCH_MASK`), so a fast-path
// lifetime bitfield can never be misread as an arena index (#193). Variance only needs 2 bits
// (invariant/covariant/contravariant), so 3 is ample.
pub const FAST_PARAM_REGION_MAX: u16 = 0x0FFF;
pub const FAST_PARAM_VARIANCE_MASK: u16 = 0x0007;

// Slot 0 is the *return* slot, and it reserves the top 3 bits of its region field for the return
// provenance code (#265): `[region:9][prov:3][variance:3][reserved:1]`. Slots 1-3 keep the full
// 12-bit region. The code names which parameter a returned reference derives from — inline in the
// type's identity, so the cross-module borrow check reads it from the `TypeId` with no side table:
//   0       = no provenance (not a reference, or a purely-local return)
//   1..=4   = derives from parameter slot 0..=3
//   7       = conservative top (may derive from any parameter) — today's all-arguments behaviour
//   5, 6    = reserved
// A signature that does not fit the inline budget (>4 reference params, return nesting >511) encodes
// `7` and degrades to the conservative rule — graceful and local, never unsound.
pub const FAST_RETURN_PROV_SHIFT: u16 = 9;
pub const FAST_RETURN_PROV_MASK: u16 = 0x0E00;

// Specific High-Frequency Attribute Flags
pub const ATTR_INLINE: u64 = 1 << 52;
pub const ATTR_INLINE_ALWAYS: u64 = 1 << 53;
pub const ATTR_COLD: u64 = 1 << 54;
pub const ATTR_MUST_USE: u64 = 1 << 55;

pub const TYPE_IS_POD: u64 = 1 << 44;
pub const LOCAL_DEFERRED_BIT: u64 = 1 << 43;
pub const SYNTHETIC_MONO_FLAG: u64 = 1 << 42;
pub const IS_GENERIC_INST_FLAG: u64 = 1 << 41;

/// EVAL-ONLY (#295/#296, never merged): word 2 holds a *content digest* of the instantiation's
/// argument list rather than an arena index, for `--intern-mode=content`.
///
/// This is a distinct bit rather than a reuse of an existing state on purpose. "`IS_GENERIC_INST`
/// set, `LOCAL_DEFERRED` clear" already means *post-patch global arena index*; overloading it would
/// recreate exactly the failure #193 was about -- a word read under one format having been written
/// under another. With its own bit, a digest and an index are distinguishable in the same stream,
/// which is what makes a staged migration possible at all.
///
/// Note the asymmetry with main's use of [`generic_digest`] below: a *nested argument's* digest is
/// written by `nominal_gid` without this flag, because such a GID only ever lives inside the
/// generics arena as part of a key and is never decoded. Only a GID that reaches the type *stream*
/// needs to announce which encoding word 2 carries.
pub const GENERIC_DIGEST_FLAG: u64 = 1 << 40;

/// The content digest of a generic instantiation's argument list: FNV-1a over every argument GID's
/// four words, in order, masked into word 2's 63-bit payload.
///
/// Two callers, arrived at independently and for the same underlying reason:
///
///  * `nominal_gid` (main) gives a *nested* instantiation a stable identity when it appears as an
///    argument to another (`Foo<Bar<i32>>`). An arena index cannot serve there -- the inner
///    instantiation has only a worker-local index until the reconciliation barrier, so two workers
///    would key the outer instantiation differently and dedup would never unify them.
///  * `mint_deferred_generic` under `--intern-mode=content` (this branch) uses it for the
///    instantiation's *own* identity, which removes the barrier entirely.
///
/// Both rest on the same property: a digest is computed bottom-up with no coordination, so it is
/// identical in every worker before any barrier runs. Keyed on the arguments alone, mirroring
/// `intern_generic` and `deduplication_phase` -- the base type already lives in words 0-1, so
/// `Pair<i32>` and `Box<i32>` share a digest and remain distinct GIDs.
///
/// Order-sensitive, so `Pair<f32,f64>` and `Pair<f64,f32>` differ.
pub fn generic_digest(args: &[TypeId]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for a in args {
        for w in a.words {
            h ^= w;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h & INDEX_MASK
}

/// The 256-bit Global Identifier
#[derive(Clone, Copy, PartialEq, Eq, Hash, Pod, Zeroable, Debug)]
#[repr(C)]
pub struct TypeId {
    pub words: [u64; 4],
}

impl TypeId {
    pub fn new(module_hash: u64, symbol_hash: u64, generic_hash: u64, flags: u64) -> Self {
        Self {
            words: [module_hash, symbol_hash, generic_hash, flags],
        }
    }

    pub fn module_id(&self) -> u64 {
        self.words[0]
    }
    pub fn symbol_id(&self) -> u64 {
        self.words[1]
    }
    pub fn generic_hash(&self) -> u64 {
        self.words[2]
    }

    #[inline(always)]
    pub fn is_local_deferred(&self) -> bool {
        (self.words[3] & LOCAL_DEFERRED_BIT) != 0
    }
}

/// Which arena a word-2 arena index points into. The two arenas have *independent* index spaces, so
/// a GID's index is only valid in its own arena.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Word2Arena {
    /// Pure generic instantiation: index into the generics arena (`Vec<TypeId>` slices).
    Generics,
    /// A lifetime/function slow-path entry (>4 params, or generics *and* lifetimes together): index
    /// into the `UnboundedFunctionMetadata` slow-path arena, which carries both.
    SlowMeta,
}

/// Whether a word-2 arena index is worker-local (pre-Phase-6 patch) or global (post-patch).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Word2Scope {
    Local,
    Global,
}

/// The single interpretation of GID word 2. Every producer/consumer of word 2 goes through
/// [`TypeId::classify_word2`] / [`TypeId::set_arena_index`] so its three meanings (fast-path
/// lifetime bitfield, generic arena index, slow-path lifetime index) cannot re-diverge.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Word2 {
    /// Escape-hatch bit clear: word 2 is an inline lifetime/variance bitfield (4×16-bit slots).
    FastLifetime(u64),
    /// Escape-hatch bit set: word 2 is an arena index; `arena`/`scope` come from the word-3 flags.
    Index {
        index: u64,
        arena: Word2Arena,
        scope: Word2Scope,
    },
    /// EVAL-ONLY (#295/#296): word 2 is a content digest of a generic instantiation's argument
    /// list. Final at mint time -- there is no arena to index, nothing to reconcile, and nothing to
    /// patch. Never carries a deferred bit.
    GenericDigest(u64),
}

impl TypeId {
    /// Decode word 2 — the single source of truth. `ESCAPE_HATCH_MASK` (bit 63) means "word 2 is an
    /// arena index"; the word-3 flags `IS_GENERIC_INST_FLAG` / `LOCAL_DEFERRED_BIT` disambiguate
    /// which arena and which scope.
    #[inline]
    pub fn classify_word2(&self) -> Word2 {
        if self.words[2] & ESCAPE_HATCH_MASK == 0 {
            return Word2::FastLifetime(self.words[2]);
        }
        // EVAL-ONLY (#295/#296): checked before the index decode, because a digest must never be
        // read as an index -- it would be an out-of-bounds arena reference, not a wrong answer.
        if self.words[3] & GENERIC_DIGEST_FLAG != 0 {
            return Word2::GenericDigest(self.words[2] & INDEX_MASK);
        }
        let arena = if self.words[3] & IS_GENERIC_INST_FLAG != 0 {
            Word2Arena::Generics
        } else {
            Word2Arena::SlowMeta
        };
        let scope = if self.words[3] & LOCAL_DEFERRED_BIT != 0 {
            Word2Scope::Local
        } else {
            Word2Scope::Global
        };
        Word2::Index {
            index: self.words[2] & INDEX_MASK,
            arena,
            scope,
        }
    }

    /// Encode word 2 as an arena index: sets the escape-hatch bit and the `arena`/`scope` word-3
    /// flags, preserving words 0/1 and the other word-3 bits. The inverse of [`Self::classify_word2`].
    #[inline]
    pub fn set_arena_index(&mut self, index: u64, arena: Word2Arena, scope: Word2Scope) {
        debug_assert!(
            index & ESCAPE_HATCH_MASK == 0,
            "arena index must fit in 63 bits"
        );
        self.words[2] = ESCAPE_HATCH_MASK | (index & INDEX_MASK);
        match arena {
            Word2Arena::Generics => self.words[3] |= IS_GENERIC_INST_FLAG,
            Word2Arena::SlowMeta => self.words[3] &= !IS_GENERIC_INST_FLAG,
        }
        match scope {
            Word2Scope::Local => self.words[3] |= LOCAL_DEFERRED_BIT,
            Word2Scope::Global => self.words[3] &= !LOCAL_DEFERRED_BIT,
        }
        // An index is not a digest. Clearing here means a GID cannot end up claiming both
        // encodings, whichever setter ran last.
        self.words[3] &= !GENERIC_DIGEST_FLAG;
    }

    /// EVAL-ONLY (#295/#296): encode word 2 as a content digest of the argument list.
    ///
    /// Sets `IS_GENERIC_INST_FLAG` (this *is* a generic instantiation) and `GENERIC_DIGEST_FLAG`
    /// (word 2 is a digest, not an index), and clears `LOCAL_DEFERRED_BIT` -- the identifier is
    /// final as minted, which is the entire point.
    #[inline]
    pub fn set_generic_digest(&mut self, digest: u64) {
        debug_assert!(
            digest & ESCAPE_HATCH_MASK == 0,
            "digest must fit in 63 bits"
        );
        self.words[2] = ESCAPE_HATCH_MASK | (digest & INDEX_MASK);
        self.words[3] |= IS_GENERIC_INST_FLAG | GENERIC_DIGEST_FLAG;
        self.words[3] &= !LOCAL_DEFERRED_BIT;
    }
}

// Mock structure for complex, unbounded parameter layouts (Slow Path)
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnboundedFunctionMetadata {
    pub type_arguments: Vec<TypeId>,
    pub lifetime_regions: Vec<u32>,
    pub trait_vtables: Vec<u64>, // Architectural Fix: Stores resolved trait implementation IDs
}

#[derive(Debug)]
pub enum LifetimeSignature<'a> {
    /// 99% Common Case: Raw bitmask payload contained entirely within CPU registers.
    FastPath(u64),
    /// < 1% Outlier Case: Immutable reference to un-sharded, deep heap metadata.
    SlowPath(&'a UnboundedFunctionMetadata),
}

impl TypeId {
    /// Inspects the status of the escape hatch to determine parameter layout strategy
    #[inline(always)]
    pub fn lifetime_context<'sess>(
        &self,
        arena: &'sess [UnboundedFunctionMetadata],
    ) -> LifetimeSignature<'sess> {
        let word_2 = self.words[2];

        if (word_2 & ESCAPE_HATCH_MASK) != 0 {
            // SLOW PATH: Extract the clean 63-bit index
            let index = (word_2 & INDEX_MASK) as usize;
            LifetimeSignature::SlowPath(&arena[index])
        } else {
            // FAST PATH: Return the register contents for bitwise analysis
            LifetimeSignature::FastPath(word_2)
        }
    }

    /// Helper to extract a specific parameter's 16-bit payload on the fast path
    #[inline(always)]
    pub fn extract_fast_param(&self, param_index: usize) -> u16 {
        debug_assert!(
            param_index < 4,
            "Fast path only supports up to 4 parameters"
        );
        let word_2 = self.words[2];
        ((word_2 >> (param_index * 16)) & 0xFFFF) as u16
    }

    /// Sets a 12-bit lifetime region and 4-bit variance into a specific parameter index.
    /// If the region exceeds 4095, it returns an error to indicate the caller MUST flip the escape hatch and use the Slow Path.
    #[inline(always)]
    pub fn try_set_fast_param(
        &mut self,
        param_index: usize,
        region_id: u16,
        variance_flags: u8,
    ) -> Result<(), &'static str> {
        debug_assert!(
            param_index < 4,
            "Fast path only supports up to 4 parameters"
        );
        if region_id > FAST_PARAM_REGION_MAX {
            return Err("Lifetime region overflowed 12 bits. Must use Slow Path.");
        }
        let payload = ((variance_flags as u16 & FAST_PARAM_VARIANCE_MASK) << 12)
            | (region_id & FAST_PARAM_REGION_MAX);
        let shift = param_index * 16;
        let mask = !(0xFFFF_u64 << shift);
        self.words[2] = (self.words[2] & mask) | ((payload as u64) << shift);
        Ok(())
    }

    /// Read slot 0's 3-bit return-provenance code (#265). See [`FAST_RETURN_PROV_MASK`] for the
    /// encoding. A `TypeId` that never had a code set reads `0` (no provenance), so this is safe to
    /// call on any type — a plain reference lowered into slot 0 carries region+variance only.
    #[inline(always)]
    pub fn extract_return_provenance(&self) -> u8 {
        ((self.extract_fast_param(0) & FAST_RETURN_PROV_MASK) >> FAST_RETURN_PROV_SHIFT) as u8
    }

    /// Pack a 3-bit return-provenance code into slot 0 (#265), leaving its region and variance bits
    /// untouched. Slot 0's region is only 9 bits wide (the top 3 are these provenance bits), so a
    /// return region must already be clamped to that width (`borrow::region_for_depth_slot0`) before a
    /// code is set — otherwise the region would overlap and corrupt the code. Only the low 3 bits of
    /// `prov` are used.
    #[inline(always)]
    pub fn set_return_provenance(&mut self, prov: u8) {
        let slot = self.extract_fast_param(0);
        let packed = (slot & !FAST_RETURN_PROV_MASK)
            | (((prov as u16) << FAST_RETURN_PROV_SHIFT) & FAST_RETURN_PROV_MASK);
        self.words[2] = (self.words[2] & !0xFFFF) | (packed as u64);
    }
}

/// Which files can call a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    /// No `pub`: only the file that declares it.
    Private,
    /// `pkg`: any file of the same package.
    Package,
    /// `pub`: any file.
    Public,
}

impl TypeId {
    /// Extracts the visibility enum directly from the register byte stream
    #[inline(always)]
    pub fn visibility(&self) -> Visibility {
        let vis_bits = (self.words[3] & VISIBILITY_MASK) >> 60;
        match vis_bits {
            0 => Visibility::Private,
            1 => Visibility::Package,
            2 => Visibility::Public,
            _ => {
                #[cfg(debug_assertions)]
                panic!("Invalid visibility bits: {:b}", vis_bits);
                #[cfg(not(debug_assertions))]
                Visibility::Private
            }
        }
    }

    /// High-performance check for backends to see if they can bypass destructor code paths
    #[inline(always)]
    pub fn is_trivially_copyable(&self) -> bool {
        // Evaluate POD bit status with zero memory dereferencing
        (self.words[3] & TYPE_IS_POD) != 0
    }

    /// Instant verification to assist inline optimizations
    #[inline(always)]
    pub fn should_inline(&self) -> bool {
        (self.words[3] & (ATTR_INLINE | ATTR_INLINE_ALWAYS)) != 0
    }

    /// Mutation helper used during the parsing/declaration phase to bake flags in
    #[inline(always)]
    pub fn with_flags(&mut self, flags_mask: u64) {
        self.words[3] |= flags_mask;
    }

    /// Mutation helper used to set visibility
    #[inline(always)]
    pub fn with_visibility(&mut self, vis: Visibility) {
        // Clear existing visibility bits
        self.words[3] &= !VISIBILITY_MASK;
        let vis_bits = match vis {
            Visibility::Private => 0,
            Visibility::Package => 1,
            Visibility::Public => 2,
        };
        self.words[3] |= vis_bits << 60;
    }
}

/// Serializes an entire dictionary of `TypeId` structures into a zero-copy byte stream.
/// This enables lightning-fast saving of incremental compilation metadata.
pub fn serialize_metadata_symbols<W: std::io::Write>(
    unique_types: &[TypeId],
    output: &mut W,
) -> std::io::Result<()> {
    let len = unique_types.len() as u64;
    output.write_all(&len.to_le_bytes())?;

    // Cast the entire slice to raw bytes instantly (Zero-allocation)
    let bytes: &[u8] = bytemuck::cast_slice(unique_types);
    output.write_all(bytes)?;
    Ok(())
}

/// Maps a byte array back into a slice of `TypeId`s without allocating new memory
/// or chasing pointers. Returns `Err` when the length header is missing or the
/// dictionary is shorter than it claims, so a truncated or empty buffer is not
/// read with `split_at`.
pub fn deserialize_metadata_symbols(bytes: &[u8]) -> Result<(&[TypeId], &[u8]), String> {
    if bytes.len() < 8 {
        return Err("vxlib: type dictionary is truncated (not a valid interface)".into());
    }
    let (len_bytes, remaining) = bytes.split_at(8);
    let len = u64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
    let byte_len = len
        .checked_mul(std::mem::size_of::<TypeId>())
        .ok_or_else(|| "vxlib: type dictionary length is too large".to_string())?;
    if remaining.len() < byte_len {
        return Err("vxlib: type dictionary is truncated (not a valid interface)".into());
    }
    let (dict_bytes, rest) = remaining.split_at(byte_len);

    // Cast raw file bytes straight into a Rust slice with zero overhead
    let types: &[TypeId] = bytemuck::cast_slice(dict_bytes);
    Ok((types, rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The word-2 codec round-trips every arena/scope, preserves identity (words 0/1), and keeps a
    /// fast-path lifetime bitfield distinguishable from an arena index (#193).
    #[test]
    fn word2_codec_roundtrips_and_distinguishes_fast_from_arena() {
        // Fast-path lifetime bitfield: escape-hatch clear -> FastLifetime.
        let mut fl = TypeId::new(1, 2, 0, 0);
        fl.try_set_fast_param(0, 7, 0x1).unwrap();
        assert!(matches!(fl.classify_word2(), Word2::FastLifetime(_)));

        for arena in [Word2Arena::Generics, Word2Arena::SlowMeta] {
            for scope in [Word2Scope::Local, Word2Scope::Global] {
                let mut id = TypeId::new(0xAAAA, 0xBBBB, 0, 0);
                id.set_arena_index(5, arena, scope);

                // Escape-hatch set; identity (words 0/1) preserved.
                assert_ne!(id.words[2] & ESCAPE_HATCH_MASK, 0);
                assert_eq!([id.words[0], id.words[1]], [0xAAAA, 0xBBBB]);

                // An arena index is never misread as a fast-path lifetime bitfield (the #193 bug).
                match id.classify_word2() {
                    Word2::Index {
                        index,
                        arena: a,
                        scope: s,
                    } => assert_eq!((index, a, s), (5, arena, scope)),
                    Word2::FastLifetime(_) => panic!("arena index misread as fast-path lifetime"),
                    Word2::GenericDigest(_) => panic!("arena index misread as a content digest"),
                }
            }
        }
    }

    /// EVAL-ONLY (#295/#296): a content digest and an arena index are distinguishable in the same
    /// stream, and neither can be read as the other. This is the property that makes the digest a
    /// *new* word-2 regime rather than an overload of an existing one -- overloading is how the
    /// #193 bug happened, and a digest misread as an index is an out-of-bounds arena reference.
    #[test]
    fn content_digest_and_arena_index_are_not_confusable() {
        let mut d = TypeId::new(0xAAAA, 0xBBBB, 0, 0);
        d.set_generic_digest(generic_digest(&[TypeId::new(0, 0x1111, 0, 0)]));
        assert_eq!([d.words[0], d.words[1]], [0xAAAA, 0xBBBB]);
        assert!(!d.is_local_deferred(), "a digest is final as minted");
        assert!(matches!(d.classify_word2(), Word2::GenericDigest(_)));

        // Setting an index afterwards must fully leave the digest regime, and vice versa.
        let mut back = d;
        back.set_arena_index(5, Word2Arena::Generics, Word2Scope::Global);
        assert!(matches!(
            back.classify_word2(),
            Word2::Index { index: 5, .. }
        ));
        let mut fwd = back;
        fwd.set_generic_digest(9);
        assert!(matches!(fwd.classify_word2(), Word2::GenericDigest(9)));

        // Distinct argument lists get distinct digests, and order is significant.
        let a = TypeId::new(0, 0x1111, 0, 0);
        let b = TypeId::new(0, 0x2222, 0, 0);
        assert_ne!(generic_digest(&[a]), generic_digest(&[b]));
        assert_ne!(generic_digest(&[a, b]), generic_digest(&[b, a]));
        assert_eq!(generic_digest(&[a, b]), generic_digest(&[a, b]));
        // Nesting composes: an argument that is itself an instantiation is just another GID, which
        // is precisely what the arena scheme could not represent (#305).
        let mut nested_x = TypeId::new(3, 4, 0, 0);
        nested_x.set_generic_digest(generic_digest(&[a]));
        let mut nested_y = TypeId::new(5, 6, 0, 0);
        nested_y.set_generic_digest(generic_digest(&[a]));
        assert_ne!(
            generic_digest(&[nested_x]),
            generic_digest(&[nested_y]),
            "Foo<Bar<T>> and Foo<Baz<T>> must not collide"
        );
    }

    #[test]
    fn test_type_id_initialization() {
        let tid = TypeId::new(0x1122, 0x3344, 0x5566, 0x7788);
        assert_eq!(tid.module_id(), 0x1122);
        assert_eq!(tid.symbol_id(), 0x3344);
        assert_eq!(tid.generic_hash(), 0x5566);
    }

    #[test]
    fn test_visibility_extraction() {
        let mut tid = TypeId::new(0, 0, 0, 0);
        assert_eq!(tid.visibility(), Visibility::Private);

        tid.with_visibility(Visibility::Package);
        assert_eq!(tid.visibility(), Visibility::Package);

        tid.with_visibility(Visibility::Public);
        assert_eq!(tid.visibility(), Visibility::Public);
    }

    #[test]
    fn test_compiler_flags() {
        let mut tid = TypeId::new(0, 0, 0, 0);
        assert!(!tid.is_trivially_copyable());
        assert!(!tid.should_inline());

        tid.with_flags(TYPE_IS_POD);
        assert!(tid.is_trivially_copyable());

        tid.with_flags(ATTR_INLINE);
        assert!(tid.should_inline());

        // Reset and test other flags
        let mut tid2 = TypeId::new(0, 0, 0, 0);
        tid2.with_flags(ATTR_INLINE_ALWAYS);
        assert!(tid2.should_inline());

        let mut tid3 = TypeId::new(0, 0, 0, 0);
        tid3.with_flags(ATTR_COLD | ATTR_MUST_USE | SYNTHETIC_MONO_FLAG | LOCAL_DEFERRED_BIT);
        assert_eq!((tid3.words[3] & ATTR_COLD), ATTR_COLD);
        assert_eq!((tid3.words[3] & ATTR_MUST_USE), ATTR_MUST_USE);
        assert_eq!((tid3.words[3] & SYNTHETIC_MONO_FLAG), SYNTHETIC_MONO_FLAG);
        assert!(tid3.is_local_deferred());
    }

    #[test]
    fn test_fast_path_extraction() {
        use crate::session::{GlobalSession, LocalWorkerState};
        let global = std::sync::Arc::new(GlobalSession::new(1));
        let worker = LocalWorkerState::new(global);
        // Setup Word 2: Param 0 = 0xAAAA, Param 1 = 0xBBBB, Param 2 = 0xCCCC, Param 3 = 0x5DDD (to keep bit 63 unset)
        let word_2 = 0x5DDD_CCCC_BBBB_AAAA;
        let tid = TypeId::new(0, 0, word_2, 0);

        if let LifetimeSignature::FastPath(val) = worker.resolve_lifetime(&tid) {
            assert_eq!(val, word_2);
        } else {
            panic!("Expected FastPath");
        }

        assert_eq!(tid.extract_fast_param(0), 0xAAAA);
        assert_eq!(tid.extract_fast_param(1), 0xBBBB);
        assert_eq!(tid.extract_fast_param(2), 0xCCCC);
        assert_eq!(tid.extract_fast_param(3), 0x5DDD);
    }

    #[test]
    fn test_fast_path_lifetime_overflow() {
        let mut tid = TypeId::new(0, 0, 0, 0);

        // Setting a valid lifetime (4095 is the max 12-bit value)
        assert!(tid.try_set_fast_param(0, 4095, 0).is_ok());

        // Setting an invalid lifetime (4096) should return an Err
        assert!(tid.try_set_fast_param(1, 4096, 0).is_err());
    }

    #[test]
    fn test_slow_path_arena() {
        use crate::session::{GlobalSession, LocalWorkerState};
        let global = std::sync::Arc::new(GlobalSession::new(1));
        let mut worker = LocalWorkerState::new(global);
        // Insert a dummy item into the local arena
        let index = {
            let idx = worker.local_slow_path_arena.len();
            worker
                .local_slow_path_arena
                .push(UnboundedFunctionMetadata {
                    type_arguments: vec![],
                    lifetime_regions: vec![42],
                    trait_vtables: vec![100],
                });
            idx as u64
        };

        // Construct a TypeId with the escape hatch bit and local deferred bit set
        let word_2 = ESCAPE_HATCH_MASK | index;
        let mut tid = TypeId::new(0, 0, word_2, 0);
        tid.words[3] |= LOCAL_DEFERRED_BIT;

        if let LifetimeSignature::SlowPath(meta) = worker.resolve_lifetime(&tid) {
            assert_eq!(meta.lifetime_regions[0], 42);
            assert_eq!(meta.trait_vtables[0], 100);
        } else {
            panic!("Expected SlowPath");
        }
    }

    #[test]
    fn fast_param_never_touches_escape_hatch_bit() {
        // W2 (#193): the 4th fast param's variance field must not reach bit 63, or a fully-packed
        // fast-path lifetime GID would be misread as an arena index. With FAST_PARAM_VARIANCE_MASK
        // = 0x0007 the variance occupies bits 12..15 of each slot, leaving slot bit 15 (word-2 bit
        // 63) free. Pack every param to the max and assert the escape hatch stays clear.
        let mut tid = TypeId::new(0, 0, 0, 0);
        for p in 0..4 {
            tid.try_set_fast_param(p, FAST_PARAM_REGION_MAX, 0xFF)
                .unwrap();
        }
        assert_eq!(
            tid.words[2] & ESCAPE_HATCH_MASK,
            0,
            "a fully-packed fast-path word 2 must leave bit 63 clear"
        );
        assert!(matches!(tid.classify_word2(), Word2::FastLifetime(_)));
    }

    #[test]
    fn generic_deferred_gid_is_not_misread_as_lifetime() {
        // W4 (#193): the word-2 double-booking bug. A generic deferred GID sets the escape-hatch
        // bit with its arena index in word 2; before the codec, `resolve_lifetime` read that index
        // as a lifetime slow-path index (SlowPath) or, on the fast branch, as a lifetime bitfield.
        // Now it routes via `classify_word2`: a pure generic instantiation carries no lifetime, so
        // it must resolve to FastPath(0) — never to a slow-path arena lookup keyed by the generics
        // index (which would read the wrong arena / panic).
        use crate::session::{GlobalSession, LocalWorkerState};
        let global = std::sync::Arc::new(GlobalSession::new(1));
        let worker = LocalWorkerState::new(global);

        let mut g = TypeId::new(0xAA, 0xBB, 0, 0);
        // Offset index 3 in the local generics arena, exactly as `mint_deferred_generic` encodes it.
        g.set_arena_index(3, Word2Arena::Generics, Word2Scope::Local);

        match worker.resolve_lifetime(&g) {
            LifetimeSignature::FastPath(bits) => assert_eq!(
                bits, 0,
                "a generic GID is lifetime-unconstrained, not a bitfield carrying its arena index"
            ),
            LifetimeSignature::SlowPath(_) => {
                panic!("generic GID must not route to the lifetime slow-path arena")
            }
        }
    }

    #[test]
    fn test_zero_copy_serialization() {
        let mut t1 = TypeId::new(1, 2, 3, 0);
        t1.with_flags(TYPE_IS_POD);
        let mut t2 = TypeId::new(4, 5, 6, 0);
        t2.with_visibility(Visibility::Public);

        let dict = vec![t1, t2];
        let mut buffer = Vec::new();
        serialize_metadata_symbols(&dict, &mut buffer).unwrap();

        // The length header is 8 bytes, plus 2 TypeIds (32 bytes each) = 72 bytes total.
        assert_eq!(buffer.len(), 72);

        let (deserialized, remaining) = deserialize_metadata_symbols(&buffer).unwrap();
        assert_eq!(remaining.len(), 0);
        assert_eq!(deserialized.len(), 2);

        assert_eq!(deserialized[0], t1);
        assert!(deserialized[0].is_trivially_copyable());

        assert_eq!(deserialized[1], t2);
        assert_eq!(deserialized[1].visibility(), Visibility::Public);
    }

    /// An empty or truncated buffer used to panic in `split_at`. It is an error now (#4600).
    #[test]
    fn deserialize_metadata_symbols_rejects_a_truncated_buffer() {
        for bytes in [b"" as &[u8], b"short", b"\x01\x00\x00\x00\x00\x00\x00\x00"] {
            assert!(
                deserialize_metadata_symbols(bytes).is_err(),
                "expected an error for a {}-byte buffer",
                bytes.len()
            );
        }
    }

    /// The slot-0 return-provenance code round-trips through set/extract for every legal value (#265).
    #[test]
    fn return_provenance_round_trips_in_slot0() {
        for code in 0u8..=7 {
            let mut tid = TypeId::new(0, 0, 0, 0);
            tid.set_return_provenance(code);
            assert_eq!(
                tid.extract_return_provenance(),
                code,
                "provenance code {code} must survive a set/extract round-trip"
            );
        }
    }

    /// A `TypeId` that never had a code set reads `0` — a plain reference in slot 0 carries no
    /// provenance, so `extract_return_provenance` is safe on any type (#265).
    #[test]
    fn return_provenance_defaults_to_zero() {
        let mut tid = TypeId::new(0, 0, 0, 0);
        tid.try_set_fast_param(0, 5, 0x1).unwrap(); // an ordinary borrow lifetime, region 5
        assert_eq!(tid.extract_return_provenance(), 0);
    }

    /// Setting the code leaves slot 0's 9-bit region and its variance untouched, and the code never
    /// bleeds into the region readout — the separation the narrowed field depends on (#265).
    #[test]
    fn return_provenance_does_not_disturb_region_or_variance() {
        let mut tid = TypeId::new(0, 0, 0, 0);
        // Region 300 fits the 9-bit slot-0 field (max 511); variance covariant (0x1).
        tid.try_set_fast_param(0, 300, 0x1).unwrap();
        tid.set_return_provenance(4);
        let slot = tid.extract_fast_param(0);
        assert_eq!(tid.extract_return_provenance(), 4, "code preserved");
        assert_eq!(slot & 0x01FF, 300, "9-bit region preserved, code excluded");
        assert_eq!((slot & 0xF000) >> 12, 0x1, "variance preserved");
        // Overwriting the code does not touch the region.
        tid.set_return_provenance(7);
        assert_eq!(tid.extract_fast_param(0) & 0x01FF, 300);
        assert_eq!(tid.extract_return_provenance(), 7);
    }
}
