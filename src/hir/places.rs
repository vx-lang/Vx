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
        // An in-bounds unknown index selects a row within this range. Two views over disjoint
        // ranges stay separate only when a run-time check stops an out-of-bounds index.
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

/// One half-open interval per axis. Step 1 fills only the first axis.
#[derive(Clone, PartialEq, Eq, Debug)]
struct RangeBox {
    axes: Vec<Rows>,
}

impl RangeBox {
    fn first_axis(rows: Rows) -> Self {
        Self { axes: vec![rows] }
    }

    fn first(&self) -> Rows {
        self.axes[0]
    }

    fn overlaps(&self, other: &Self) -> bool {
        self.axes
            .iter()
            .zip(&other.axes)
            .all(|(a, b)| a.overlaps(*b))
    }

    fn pick_range(&self, inner: &Self) -> Self {
        let mut axes = self.axes.clone();
        for (i, inner_axis) in inner.axes.iter().enumerate() {
            if let Some(axis) = axes.get_mut(i) {
                *axis = axis.pick_range(*inner_axis);
            } else {
                axes.push(*inner_axis);
            }
        }
        Self { axes }
    }

    fn spell(&self) -> String {
        let mut out = String::from("[");
        for (i, axis) in self.axes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            match *axis {
                Rows::Any => out.push_str(".."),
                Rows::Known { start, end } => {
                    use std::fmt::Write;
                    let _ = write!(out, "{start}..{end}");
                }
            }
        }
        out.push(']');
        out
    }

    fn parse(body: &str) -> Option<Self> {
        let mut axes = Vec::new();
        for part in body.split(',') {
            let axis = if part == ".." {
                Rows::Any
            } else {
                let (a, b) = part.split_once("..")?;
                let rows = Rows::known(a.parse().ok()?, b.parse().ok()?);
                if rows == Rows::Any {
                    return None;
                }
                rows
            };
            axes.push(axis);
        }
        (!axes.is_empty()).then_some(Self { axes })
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum Step<'a> {
    Field(&'a str),
    Index(Rows),
    Range(RangeBox),
    /// Further indices cannot narrow the part of the owner that this path borrows.
    Whole,
}

impl<'a> Step<'a> {
    fn of_index(index: &Expr) -> Step<'static> {
        match index {
            Expr::Range(r) => Step::Range(RangeBox::first_axis(
                r.literal_ends()
                    .map_or(Rows::Any, |(a, b)| Rows::known(a, b)),
            )),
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

    fn spell(&self) -> String {
        match self {
            Self::Field(f) => (*f).to_owned(),
            Self::Index(Rows::Any) => "[?]".into(),
            Self::Index(Rows::Known { start, end }) if end - start == 1 => format!("[{start}]"),
            Self::Index(Rows::Known { start, end }) => format!("[{start}..{end}][?]"),
            Self::Range(axes) => axes.spell(),
            Self::Whole => "[*]".into(),
        }
    }

    fn parse(s: &'a str) -> Self {
        match s {
            "[?]" => return Self::Index(Rows::Any),
            "[..]" => return Self::Range(RangeBox::first_axis(Rows::Any)),
            "[*]" => return Self::Whole,
            _ if !s.starts_with('[') => return Self::Field(s),
            _ => {}
        }
        let parse = || {
            let body = s.strip_prefix('[')?.strip_suffix(']')?;
            if let Some(bounded) = body.strip_suffix("][?") {
                let (a, b) = bounded.split_once("..")?;
                let rows = Rows::known(a.parse().ok()?, b.parse().ok()?);
                return (rows != Rows::Any).then_some(Self::Index(rows));
            }
            if body.contains("..") {
                return RangeBox::parse(body).map(Self::Range);
            }
            Rows::single(body.parse().ok()?).map(Self::Index)
        };
        parse().unwrap_or_else(|| panic!("unknown place path element `{s}`"))
    }
}

/// Mark `path` so later indices cannot narrow the borrowed part of its owner.
pub fn push_whole<T: AsRef<str> + From<String>>(path: &mut Vec<T>) {
    push(path, Step::Whole);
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

/// Does `path` borrow the entire root rather than a narrower field or index?
pub fn is_whole<T: AsRef<str>>(path: &[T]) -> bool {
    path.is_empty()
        || matches!(
            path.first().map(|s| Step::parse(s.as_ref())),
            Some(Step::Whole)
        )
}

/// Replace the first index or range in `path` and everything after it with `[*]`.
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
        // A range keeps its dimension. The next index still selects a row of the owner.
        (Some(Step::Range(outer)), Step::Index(inner)) => {
            path.pop();
            let picked = Step::Index(outer.first().pick_index(inner));
            if outer.axes.len() > 1 {
                path.push(T::from(picked.spell()));
                Step::Range(RangeBox {
                    axes: outer.axes[1..].to_vec(),
                })
            } else {
                picked
            }
        }
        (Some(Step::Range(outer)), Step::Range(inner)) => {
            path.pop();
            Step::Range(outer.pick_range(&inner))
        }
        (_, step) => step,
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
            (Step::Whole, _) | (_, Step::Whole) => return true,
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
            (Step::Range(p), Step::Range(q)) => return p.overlaps(&q),
            (Step::Range(p), Step::Index(q)) | (Step::Index(q), Step::Range(p)) => {
                return p.first().overlaps(q);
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
            Step::Whole => continue,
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
            (Step::Range(RangeBox::first_axis(Rows::Any)), "[..]"),
            (
                Step::Range(RangeBox::first_axis(Rows::known(1, 3))),
                "[1..3]",
            ),
            (
                Step::Range(RangeBox {
                    axes: vec![Rows::known(0, 2), Rows::known(1, 4)],
                }),
                "[0..2,1..4]",
            ),
            (Step::Whole, "[*]"),
        ] {
            assert_eq!(step.spell(), spelling);
            assert_eq!(spelling.starts_with('['), !matches!(step, Step::Field(_)));
            assert_eq!(Step::parse(spelling), step);
        }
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
            ("[1..3,2..5]", &["[0]", "[1]"], &["[1]", "[3]"]),
            ("[1..3,2..5]", &["[0..1,1..2]"], &["[1..2,3..4]"]),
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
            (&["[0..2,0..2]"], &["[0..2,2..4]"], false),
            (&["[0..2,0..2]"], &["[1..3,1..3]"], true),
            (&["[0..2,0..2]"], &["[0..2]"], true),
            (&["[0..2,0..2]"], &["[2..4]"], false),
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
    fn a_whole_marker_keeps_the_whole_view() {
        let mut broadcast = Vec::<String>::new();
        push_whole(&mut broadcast);
        assert_eq!(display_place("q", &broadcast), "q");
        let first = join_paths(&broadcast, &path(&["[0]"]));
        let second = join_paths(&broadcast, &path(&["[1]"]));
        assert!(paths_may_alias(&first, &second));

        let mut range = path(&["[0..2]"]);
        push_whole(&mut range);
        assert_eq!(display_place("q", &range), "q[0..2]");
        let row = join_paths(&range, &path(&["[0]"]));
        assert!(!paths_may_alias(&row, &path(&["[2]"])));
        assert_eq!(display_place("s", &["t", "[1]", "_0"]), "s.t[1].0");

        let mut field_range = path(&["r", "[0..2]", "[1]"]);
        collapse_indices(&mut field_range);
        assert_eq!(field_range, ["r", "[*]"]);
        assert!(!paths_may_alias(&field_range, &path(&["other"])));
        let mut bare_field = path(&["r"]);
        collapse_indices(&mut bare_field);
        assert_eq!(bare_field, ["r"]);
        assert!(is_whole::<&str>(&[]));
        assert!(is_whole(&["[*]"]));
        assert!(!is_whole(&["r", "[*]"]));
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
                        Step::Range(RangeBox::first_axis(Rows::known(i as u64, end as u64))),
                        slice,
                        &dims,
                        true,
                    );
                    next(
                        Step::Range(RangeBox::first_axis(Rows::Any)),
                        slice,
                        &dims,
                        false,
                    );
                }
            }
            for after in 1..=cells.len() {
                if cells.len().is_multiple_of(after) {
                    next(Step::Whole, cells, &[cells.len() / after, after], false);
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
