//===- places.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! The borrow checker and the flat lowerer both need to know which memory a place names.
//! They store paths as strings and symbols respectively. Only this module interprets the
//! indices in those paths.
use crate::symbol::Symbol;
use crate::syntax::Expr;

/// The rows a view or a single index can reach in one dimension.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rows {
    Any,
    /// Includes `start` and excludes `end`. The interval is never empty.
    Known {
        start: u64,
        end: u64,
    },
}

impl Rows {
    fn known(start: u64, end: u64) -> Self {
        if start < end {
            Self::Known { start, end }
        } else {
            Self::Any
        }
    }

    fn single(start: u64) -> Option<Self> {
        Some(Self::Known {
            start,
            end: start.checked_add(1)?,
        })
    }

    fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (Self::Known { start: a, end: b }, Self::Known { start: c, end: d }) => a < d && c < b,
            _ => true,
        }
    }

    fn pick_index(self, inner: Self) -> Self {
        // Even an unknown index must select a row within this range.
        match inner {
            Self::Any => self,
            _ => self.pick_range(inner),
        }
    }

    fn pick_range(self, inner: Self) -> Self {
        // An unknown subrange loses its starting row. A later index is relative to that row.
        let (Self::Known { start, end }, Self::Known { start: a, end: b }) = (self, inner) else {
            return Self::Any;
        };
        match (start.checked_add(a), start.checked_add(b)) {
            (Some(first), Some(last)) if last <= end => Self::known(first, last),
            _ => Self::Any,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Step<'a> {
    Field(&'a str),
    Index(Rows),
    Range(Rows),
    /// The next index selects rows of a different size. Both sizes are positive.
    Reshape {
        before: u64,
        after: u64,
    },
    /// Further indices cannot narrow the part of the owner that this path borrows.
    Whole,
}

impl<'a> Step<'a> {
    fn of_index(index: &Expr) -> Step<'static> {
        match index {
            Expr::Range(r) => Step::Range(
                r.literal_ends()
                    .map_or(Rows::Any, |(a, b)| Rows::known(a, b)),
            ),
            Expr::Number(n) => Step::Index(
                n.value
                    .parse()
                    .ok()
                    .and_then(Rows::single)
                    .unwrap_or(Rows::Any),
            ),
            _ => Step::Index(Rows::Any),
        }
    }

    fn spell(self) -> String {
        match self {
            Self::Field(f) => f.to_owned(),
            Self::Index(Rows::Any) => "[?]".into(),
            Self::Index(Rows::Known { start, end }) if end - start == 1 => format!("[{start}]"),
            Self::Index(Rows::Known { start, end }) => format!("[{start}..{end}][?]"),
            Self::Range(Rows::Any) => "[..]".into(),
            Self::Range(Rows::Known { start, end }) => format!("[{start}..{end}]"),
            Self::Reshape { before, after } => format!("[~{before}:{after}]"),
            Self::Whole => "[~]".into(),
        }
    }

    fn parse(s: &'a str) -> Self {
        match s {
            "[?]" => return Self::Index(Rows::Any),
            "[..]" => return Self::Range(Rows::Any),
            "[~]" => return Self::Whole,
            _ if !s.starts_with('[') => return Self::Field(s),
            _ => {}
        }
        let parse = || {
            let body = s.strip_prefix('[')?.strip_suffix(']')?;
            if let Some(sizes) = body.strip_prefix('~') {
                let (before, after) = sizes.split_once(':')?;
                let (before, after) = (before.parse().ok()?, after.parse().ok()?);
                return (before > 0 && after > 0).then_some(Self::Reshape { before, after });
            }
            let bounded = body.strip_suffix("][?");
            if let Some((a, b)) = bounded.unwrap_or(body).split_once("..") {
                let rows = Rows::known(a.parse().ok()?, b.parse().ok()?);
                return match (rows, bounded) {
                    (Rows::Any, _) => None,
                    (_, Some(_)) => Some(Self::Index(rows)),
                    (_, None) => Some(Self::Range(rows)),
                };
            }
            Rows::single(body.parse().ok()?).map(Self::Index)
        };
        parse().unwrap_or_else(|| panic!("unknown place path element `{s}`"))
    }
}

/// How a view changes the meaning of its next index.
#[derive(Clone, Copy, Debug)]
pub enum Reindex {
    /// The number of elements per row before and after a reshape.
    Reshape {
        before: u64,
        after: u64,
    },
    Unknown,
}

pub fn push_reindex<T: AsRef<str> + From<String>>(path: &mut Vec<T>, reindex: Reindex) {
    let step = match reindex {
        Reindex::Reshape { before, after } if before > 0 && after > 0 => {
            Step::Reshape { before, after }
        }
        _ => Step::Whole,
    };
    push(path, step);
}

pub fn push_index<T: AsRef<str> + From<String>>(path: &mut Vec<T>, index: &Expr) {
    push(path, Step::of_index(index));
}

/// Resolve a path within a view relative to the view's owner.
pub fn join_paths<T: AsRef<str> + From<String> + Clone>(outer: &[T], inner: &[T]) -> Vec<T> {
    let mut path = outer.to_vec();
    for element in inner {
        push(&mut path, Step::parse(element.as_ref()));
    }
    path
}

/// Resolve a path reached through a reference variable whose own borrow path is `outer`.
/// A reborrow or function return can point inside `outer` without recording the inner offset,
/// so an index through the reference must not narrow a range or translate a reshape, and a
/// range through the reference stays within `outer`.
pub fn join_through_reference<T: AsRef<str> + From<String> + Clone>(
    outer: &[T],
    inner: &[T],
) -> Vec<T> {
    let is_interval = |step: Step<'_>| match step {
        Step::Range(_) => true,
        Step::Index(Rows::Known { start, end }) => end - start > 1,
        _ => false,
    };
    let outer_coarse = outer.last().is_some_and(|last| {
        let step = Step::parse(last.as_ref());
        is_interval(step) || matches!(step, Step::Reshape { .. })
    });
    let inner_has_interval = inner
        .iter()
        .any(|elem| is_interval(Step::parse(elem.as_ref())));
    if outer_coarse || inner_has_interval {
        let mut path = outer.to_vec();
        push(&mut path, Step::Whole);
        return path;
    }
    join_paths(outer, inner)
}

/// Replace the first index or range in `path` and everything after it with `[~]`.
/// Keeps leading field names intact while stopping indices on a broadcast from appearing disjoint.
pub fn collapse_indices<T: AsRef<str> + From<String>>(path: &mut Vec<T>) {
    if let Some(pos) = path
        .iter()
        .position(|elem| !matches!(Step::parse(elem.as_ref()), Step::Field(_)))
    {
        path.truncate(pos);
        push(path, Step::Whole);
    }
}

fn push<T: AsRef<str> + From<String>>(path: &mut Vec<T>, step: Step<'_>) {
    let step = match (path.last().map(|s| Step::parse(s.as_ref())), step) {
        (Some(Step::Whole), _) => return,
        (Some(Step::Reshape { before, after }), _) => {
            path.pop();
            // Cover every original row touched by the reshaped rows. The columns no longer
            // line up, so a later index cannot narrow this interval.
            if let Step::Index(Rows::Known { start, end })
            | Step::Range(Rows::Known { start, end }) = step
            {
                if let (Some(a), Some(b)) = (start.checked_mul(after), end.checked_mul(after)) {
                    push(
                        path,
                        Step::Range(Rows::known(a / before, b.div_ceil(before))),
                    );
                }
            }
            push(path, Step::Whole);
            return;
        }
        // A range keeps its dimension. The next index still selects a row of the owner.
        (Some(Step::Range(outer)), Step::Index(inner)) => {
            path.pop();
            Step::Index(outer.pick_index(inner))
        }
        (Some(Step::Range(outer)), Step::Range(inner)) => {
            path.pop();
            Step::Range(outer.pick_range(inner))
        }
        _ => step,
    };
    path.push(T::from(step.spell()));
}

/// The root local and path of a place, such as `q[0].x`, or `None` for an unnamed value.
pub fn base_and_path(e: &Expr) -> Option<(Symbol, Vec<Symbol>)> {
    match e {
        Expr::Identifier(id) => Some((id.name.clone(), Vec::new())),
        Expr::MemberAccess(m) => {
            let (root, mut path) = base_and_path(&m.base)?;
            path.push(m.member.clone());
            Some((root, path))
        }
        Expr::IndexAccess(ix) => {
            let (root, mut path) = base_and_path(&ix.base)?;
            push_index(&mut path, &ix.index);
            Some((root, path))
        }
        _ => None,
    }
}

/// Can two paths from the same root reach any of the same memory?
pub fn paths_may_alias<T: AsRef<str>>(a: &[T], b: &[T]) -> bool {
    for (x, y) in a.iter().zip(b) {
        match (Step::parse(x.as_ref()), Step::parse(y.as_ref())) {
            (Step::Whole | Step::Reshape { .. }, _) | (_, Step::Whole | Step::Reshape { .. }) => {
                return true
            }
            (Step::Field(f), Step::Field(g)) => {
                if f != g {
                    return false;
                }
            }
            (Step::Field(_), _) | (_, Step::Field(_)) => return true,
            (Step::Index(p), Step::Index(q)) => {
                if !p.overlaps(q) {
                    return false;
                }
            }
            // Only two single indices advance to the same next dimension.
            (Step::Index(p) | Step::Range(p), Step::Index(q) | Step::Range(q)) => {
                return p.overlaps(q);
            }
        }
    }
    true
}

/// Print fields and indices as the programmer writes them, including tuple fields like `t.0`.
pub fn display_place<T: AsRef<str>>(root: &str, path: &[T]) -> String {
    let mut out = root.to_string();
    for p in path {
        let p = p.as_ref();
        match Step::parse(p) {
            Step::Whole | Step::Reshape { .. } => continue,
            Step::Index(_) | Step::Range(_) => out.push_str(p),
            Step::Field(f) => {
                out.push('.');
                match f.strip_prefix('_') {
                    Some(n) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => {
                        out.push_str(n)
                    }
                    _ => out.push_str(f),
                }
            }
        }
    }
    out
}

/// A moved place as the checker records it, `p.a` or `t._0`, as it reads in a message.
pub fn display_dotted(place: &str) -> String {
    let mut parts = place.split('.');
    let root = parts.next().unwrap_or_default();
    let path: Vec<&str> = parts.collect();
    display_place(root, &path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(elements: &[&str]) -> Vec<String> {
        elements.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn only_fields_lack_an_opening_bracket() {
        for (step, spelling) in [
            (Step::Field("t"), "t"),
            (Step::Index(Rows::Any), "[?]"),
            (Step::Index(Rows::known(1, 2)), "[1]"),
            (Step::Index(Rows::known(1, 3)), "[1..3][?]"),
            (Step::Range(Rows::Any), "[..]"),
            (Step::Range(Rows::known(1, 3)), "[1..3]"),
            (
                Step::Reshape {
                    before: 4,
                    after: 2,
                },
                "[~4:2]",
            ),
            (Step::Whole, "[~]"),
        ] {
            assert_eq!(step.spell(), spelling);
            assert_eq!(spelling.starts_with('['), !matches!(step, Step::Field(_)));
            assert_eq!(Step::parse(spelling), step);
        }
    }

    #[test]
    #[should_panic(expected = "unknown place path element")]
    fn a_reshape_cannot_have_zero_elements_per_row() {
        Step::parse("[~0:2]");
    }

    #[test]
    fn indices_are_relative_to_the_start_of_a_range() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            ("[1..3]", &["[1]"], &["[2]"]),
            ("[1..3]", &["[0..1]"], &["[1..2]"]),
            ("[1..3]", &["[2]"], &["[?]"]),
            ("[1..3]", &["[0..3]"], &["[..]"]),
            ("[1..3]", &["[?]"], &["[1..3][?]"]),
            ("[1..3]", &["[?]", "[0]"], &["[1..3][?]", "[0]"]),
            ("[1..2]", &["[?]"], &["[1]"]),
            ("[0..4]", &["[..]", "[1]"], &["[?]"]),
            ("[1..4]", &["[0..2][?]"], &["[1..3][?]"]),
        ];
        for &(outer, inner, expected) in cases {
            assert_eq!(
                join_paths(&path(&[outer]), &path(inner)),
                expected,
                "{outer} {inner:?}"
            );
        }
        let last_row = format!("[{}..{}]", u64::MAX - 1, u64::MAX);
        assert_eq!(join_paths(&[last_row], &path(&["[3]"])), ["[?]"]);
        assert_eq!(Rows::single(u64::MAX), None);
        assert_eq!(Rows::known(2, 2), Rows::Any);
        assert_eq!(Rows::known(2, 1), Rows::Any);
    }

    #[test]
    fn only_matching_dimensions_can_prove_places_disjoint() {
        let cases: &[(&[&str], &[&str], bool)] = &[
            (&["[0..2]"], &["[2..4]"], false),
            (&["[0..2]"], &["[1..3]"], true),
            (&["[0..2]"], &["[1]"], true),
            (&["[0..2]"], &["[2]"], false),
            (&["[0..2][?]"], &["[1]"], true),
            (&["[0..2][?]"], &["[2]"], false),
            (&["[0..2][?]"], &["[2..4][?]"], false),
            (&["[0..2][?]", "[0]"], &["[0..2][?]", "[1]"], false),
            (&["[0..2]", "[0]"], &["[1]", "[1]"], true),
            (&["[0]", "[0..2]"], &["[0]", "[2..4]"], false),
            (&["[0]"], &["[1]"], false),
            (&["[0]"], &["[?]"], true),
            (&["t"], &["t", "[1]"], true),
            (&["t"], &["u"], false),
            (&["t"], &["[0]"], true),
            (&["[?]", "x"], &["[1]", "y"], false),
        ];
        for &(a, b, expected) in cases {
            assert_eq!(paths_may_alias(a, b), expected, "{a:?} vs {b:?}");
            assert_eq!(paths_may_alias(b, a), expected, "{b:?} vs {a:?}");
        }
    }

    #[test]
    fn reshaped_rows_borrow_every_original_row_they_touch() {
        let reshape = |prefix: &[&str], before, after, row| {
            let mut owner = path(prefix);
            push_reindex(&mut owner, Reindex::Reshape { before, after });
            join_paths(&owner, &path(&[row]))
        };
        let field = path(&["t", "[1]"]);
        assert!(!paths_may_alias(&reshape(&["t"], 4, 2, "[0]"), &field));
        assert!(paths_may_alias(&reshape(&["t"], 4, 2, "[2]"), &field));

        let short = reshape(&["[0..2]"], 2, 1, "[1]");
        assert!(paths_may_alias(&short, &path(&["[0]"])));
        assert!(!paths_may_alias(&short, &path(&["[2]"])));
        assert!(paths_may_alias(
            &reshape(&["[0..2]"], 2, 1, "[3]"),
            &path(&["[1]"])
        ));
        assert!(paths_may_alias(
            &reshape(&[], 2, 4, "[0]"),
            &reshape(&[], 2, 2, "[1]")
        ));
        assert!(paths_may_alias(&reshape(&[], 2, 4, "[1]"), &path(&["[2]"])));
        assert_eq!(reshape(&[], 3, 2, "[1]"), ["[0..2]", "[~]"]);
        assert_eq!(reshape(&[], 3, u64::MAX, "[1]"), ["[~]"]);
        assert_eq!(reshape(&[], 3, 2, "[?]"), ["[~]"]);
    }

    #[test]
    fn a_broadcast_or_a_second_reshape_keeps_the_whole_view() {
        let mut owner = Vec::<String>::new();
        push_reindex(
            &mut owner,
            Reindex::Reshape {
                before: 4,
                after: 2,
            },
        );
        assert_eq!(display_place("q", &owner), "q");
        push_reindex(
            &mut owner,
            Reindex::Reshape {
                before: 2,
                after: 1,
            },
        );
        assert_eq!(owner, ["[~]"]);

        let mut broadcast = Vec::<String>::new();
        push_reindex(&mut broadcast, Reindex::Unknown);
        let first = join_paths(&broadcast, &path(&["[0]"]));
        let second = join_paths(&broadcast, &path(&["[1]"]));
        assert!(paths_may_alias(&first, &second));

        let mut range = path(&["[0..2]"]);
        push_reindex(&mut range, Reindex::Unknown);
        assert_eq!(display_place("q", &range), "q[0..2]");
        let row = join_paths(&range, &path(&["[0]"]));
        assert!(!paths_may_alias(&row, &path(&["[2]"])));
        assert_eq!(display_place("s", &["t", "[1]", "_0"]), "s.t[1].0");

        let mut field_range = path(&["r", "[0..2]", "[1]"]);
        collapse_indices(&mut field_range);
        assert_eq!(field_range, ["r", "[~]"]);
        assert!(!paths_may_alias(&field_range, &path(&["other"])));
        let mut bare_field = path(&["r"]);
        collapse_indices(&mut bare_field);
        assert_eq!(bare_field, ["r"]);
    }

    #[test]
    fn references_do_not_narrow_ranges_or_reshapes() {
        let range = path(&["[0..2]"]);
        let through_range = join_through_reference(&range, &path(&["[0]"]));
        assert_eq!(through_range, ["[0..2]", "[~]"]);
        assert!(paths_may_alias(&through_range, &path(&["[1]"])));
        assert!(!paths_may_alias(&through_range, &path(&["[2]"])));

        let bounded = path(&["[0..2][?]"]);
        let through_bounded = join_through_reference(&bounded, &path(&["[0]"]));
        assert_eq!(through_bounded, ["[0..2][?]", "[~]"]);
        assert!(paths_may_alias(&through_bounded, &path(&["[0]", "[1]"])));
        assert!(!paths_may_alias(&through_bounded, &path(&["[2]", "[1]"])));

        let mut reshaped = Vec::<String>::new();
        push_reindex(
            &mut reshaped,
            Reindex::Reshape {
                before: 4,
                after: 2,
            },
        );
        let through_reshape = join_through_reference(&reshaped, &path(&["[0]"]));
        assert_eq!(through_reshape, ["[~]"]);
        assert!(paths_may_alias(&through_reshape, &path(&["[1]"])));

        assert_eq!(
            join_through_reference(&Vec::<String>::new(), &path(&["[0..2]"])),
            ["[~]"]
        );
        assert_eq!(
            join_through_reference(&path(&["t"]), &path(&["[0..2]"])),
            ["t", "[~]"]
        );
        assert_eq!(
            join_through_reference(&path(&["[0]"]), &path(&["[0..2]"])),
            ["[0]", "[~]"]
        );
        assert_eq!(
            join_through_reference(&Vec::<String>::new(), &path(&["t"])),
            ["t"]
        );
    }

    #[test]
    fn paths_cover_the_cells_reachable_in_a_four_by_three_tensor() {
        use std::collections::BTreeSet;

        // Each cell has its own bit. Slice the cells directly for every legal value of
        // an unknown index or range, including when another index follows it.
        fn visit(
            cells: &[u16],
            shape: &[usize],
            path: &[String],
            exact: bool,
            remaining: usize,
            views: &mut BTreeSet<(Vec<String>, u16, bool)>,
        ) {
            let mask = cells.iter().fold(0, |a, b| a | b);
            views.insert((path.to_vec(), mask, exact));
            let Some((&rows, rest)) = shape.split_first() else {
                return;
            };
            if remaining == 0 {
                return;
            }
            let width = cells.len() / rows;
            let mut next = |step, cells: &[u16], shape: &[usize], constant| {
                let mut child = path.to_vec();
                push(&mut child, step);
                visit(
                    cells,
                    shape,
                    &child,
                    exact && constant,
                    remaining - 1,
                    views,
                );
            };
            for i in 0..rows {
                let row = &cells[i * width..(i + 1) * width];
                next(
                    Step::Index(Rows::known(i as u64, i as u64 + 1)),
                    row,
                    rest,
                    true,
                );
                next(Step::Index(Rows::Any), row, rest, false);
                for end in i + 1..=rows {
                    let slice = &cells[i * width..end * width];
                    let mut dims = shape.to_vec();
                    dims[0] = end - i;
                    next(
                        Step::Range(Rows::known(i as u64, end as u64)),
                        slice,
                        &dims,
                        true,
                    );
                    next(Step::Range(Rows::Any), slice, &dims, false);
                }
            }
            for after in 1..=cells.len() {
                if cells.len().is_multiple_of(after) {
                    let reshape = Step::Reshape {
                        before: width as u64,
                        after: after as u64,
                    };
                    next(reshape, cells, &[cells.len() / after, after], false);
                }
            }
        }

        let cells: Vec<u16> = (0..12).map(|i| 1 << i).collect();
        let mut views = BTreeSet::new();
        visit(&cells, &[4, 3], &[], true, 3, &mut views);
        for (a, a_cells, a_exact) in &views {
            for (b, b_cells, b_exact) in &views {
                let overlap = a_cells & b_cells != 0;
                if overlap || (*a_exact && *b_exact) {
                    assert_eq!(paths_may_alias(a, b), overlap, "{a:?} vs {b:?}");
                }
            }
        }
    }
}
