//! The features that one program may use.
//!
//! Each program first picks a random set of features, and the generator uses only those. This is
//! swarm testing: different programs then have very different mixes, so rare pairs of features
//! appear. A feature can also be a shape, such as a field of a call's result.

use crate::choices::Choices;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Feature {
    /// Struct types, struct literals and fields of struct variables.
    Structs,
    /// A struct with a field whose type is another struct, and field chains such as `v.x0.x1`.
    NestedStructs,
    /// Functions other than `main`, and calls to them.
    Calls,
    /// A field of a call's result, such as `fn0(1i64).x0`.
    FieldOfCall,
    /// `if c { a } else { b }` as an expression.
    IfExpr,
    /// `if c { .. } else { .. }` as a statement.
    IfStmt,
    /// `+`, `-` and `*` on `i64`.
    Arith,
    /// `<`, `<=`, `==`, `!=`, `>`, `>=` on `i64`.
    Compare,
    /// `&&`, `||` and `!` on `bool`.
    Logic,
    /// `let` without a written type.
    UntypedLets,
    /// `let mut` and assignment to it.
    MutAssign,
    /// Shared references to structs: `&v`, parameters and fields of type `&S`.
    Refs,
    /// Methods, with `self` by value or `&self`, and calls `receiver.fnN(..)`.
    Methods,
    /// `ensures !reaches(return, *p)` on functions that return a reference inside a struct.
    BorrowClauses,
    /// `Option<T>`, `Some`, `None`, and `match` that binds the value inside.
    Options,
    /// Vectors of `i64`: `splat`, lane reads and writes, and `+ - * /` lane by lane.
    Vectors,
    /// One-dimensional tensors of `i64`: literals, `fill`, element reads and writes, and
    /// `+ - * /` element by element.
    Tensors,
    /// `while` and `for` loops with a fixed number of passes.
    Loops,
    /// `break` in a loop.
    Break,
    /// `return` before the end of a function.
    EarlyReturn,
    /// Mutable references `&mut S` and the functions that take them.
    MutRefs,
    /// Raw pointers `*mut S`, `unsafe` reads through them, and `requires valid(..)` clauses.
    RawPointers,
}

impl Feature {
    pub const ALL: [Feature; 22] = [
        Feature::Structs,
        Feature::NestedStructs,
        Feature::Calls,
        Feature::FieldOfCall,
        Feature::IfExpr,
        Feature::IfStmt,
        Feature::Arith,
        Feature::Compare,
        Feature::Logic,
        Feature::UntypedLets,
        Feature::MutAssign,
        Feature::Refs,
        Feature::Methods,
        Feature::BorrowClauses,
        Feature::Options,
        Feature::Vectors,
        Feature::Tensors,
        Feature::Loops,
        Feature::Break,
        Feature::EarlyReturn,
        Feature::MutRefs,
        Feature::RawPointers,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Feature::Structs => "structs",
            Feature::NestedStructs => "nested_structs",
            Feature::Calls => "calls",
            Feature::FieldOfCall => "field_of_call",
            Feature::IfExpr => "if_expr",
            Feature::IfStmt => "if_stmt",
            Feature::Arith => "arith",
            Feature::Compare => "compare",
            Feature::Logic => "logic",
            Feature::UntypedLets => "untyped_lets",
            Feature::MutAssign => "mut_assign",
            Feature::Refs => "refs",
            Feature::Methods => "methods",
            Feature::BorrowClauses => "borrow_clauses",
            Feature::Options => "options",
            Feature::Vectors => "vectors",
            Feature::Tensors => "tensors",
            Feature::Loops => "loops",
            Feature::Break => "break",
            Feature::EarlyReturn => "early_return",
            Feature::MutRefs => "mut_refs",
            Feature::RawPointers => "raw_pointers",
        }
    }

    pub fn from_name(name: &str) -> Option<Feature> {
        Feature::ALL.into_iter().find(|f| f.name() == name)
    }

    /// The features that this feature cannot work without.
    fn needs(self) -> &'static [Feature] {
        match self {
            Feature::NestedStructs => &[Feature::Structs],
            Feature::FieldOfCall => &[Feature::Structs, Feature::Calls],
            Feature::Refs => &[Feature::Structs],
            Feature::Methods => &[Feature::Structs, Feature::Calls],
            Feature::BorrowClauses => &[Feature::Structs, Feature::Calls, Feature::Refs],
            Feature::Break => &[Feature::Loops],
            Feature::EarlyReturn => &[Feature::Calls, Feature::IfStmt],
            Feature::MutRefs => &[Feature::Structs, Feature::Calls, Feature::MutAssign],
            Feature::RawPointers => &[
                Feature::Structs,
                Feature::Calls,
                Feature::Refs,
                Feature::MutAssign,
            ],
            _ => &[],
        }
    }

    fn bit(self) -> u32 {
        1 << (self as u32)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features(u32);

impl Features {
    pub fn none() -> Self {
        Features(0)
    }

    pub fn has(self, f: Feature) -> bool {
        self.0 & f.bit() != 0
    }

    pub fn with(self, f: Feature) -> Self {
        Features(self.0 | f.bit())
    }

    /// These features, and every feature that they need.
    pub fn with_needs(self) -> Self {
        let mut out = self;
        for f in Feature::ALL {
            if self.has(f) {
                for n in f.needs() {
                    out = out.with(*n);
                }
            }
        }
        out
    }

    /// Parses a list such as `field_of_call,untyped_lets`.
    pub fn parse(list: &str) -> Result<Self, String> {
        let mut out = Features::none();
        for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let f = Feature::from_name(name).ok_or_else(|| {
                let known: Vec<_> = Feature::ALL.iter().map(|f| f.name()).collect();
                format!(
                    "unknown feature '{name}'. The features are: {}",
                    known.join(", ")
                )
            })?;
            out = out.with(f);
        }
        Ok(out.with_needs())
    }

    /// Picks the features of one program. Option 0 turns a feature off. A forced feature is
    /// always on. A feature whose needs are off is turned off.
    pub fn pick(c: &mut Choices, forced: Features) -> Self {
        let mut out = Features::none();
        for f in Feature::ALL {
            if c.flip() || forced.has(f) {
                out = out.with(f);
            }
        }
        for f in Feature::ALL {
            if out.has(f) && !f.needs().iter().all(|n| out.has(*n)) {
                out = Features(out.0 & !f.bit());
            }
        }
        out
    }

    pub fn list(self) -> Vec<Feature> {
        Feature::ALL.into_iter().filter(|f| self.has(*f)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_required_feature_brings_the_features_it_needs() {
        let f = Features::parse("field_of_call").unwrap();
        assert!(f.has(Feature::FieldOfCall));
        assert!(f.has(Feature::Structs));
        assert!(f.has(Feature::Calls));
        assert!(!f.has(Feature::IfExpr));
    }

    #[test]
    fn empty_decisions_turn_every_feature_off() {
        let mut c = Choices::replay(&[]);
        assert_eq!(Features::pick(&mut c, Features::none()), Features::none());
    }

    #[test]
    fn a_feature_without_its_needs_is_turned_off() {
        // Only field_of_call (index 3) says yes. Structs and calls say no.
        let mut c = Choices::replay(&[0, 0, 0, 1]);
        assert_eq!(Features::pick(&mut c, Features::none()), Features::none());
    }
}
