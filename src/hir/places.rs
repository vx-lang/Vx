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
use crate::syntax::{BinaryOp, Expr};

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

/// A row that a local variable gives, plus a number: the `j + 1` of `q[j + 1]`. `local` tells
/// the variable from another variable of the same name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Term<'a> {
    pub name: &'a str,
    pub local: u32,
    pub offset: i128,
}

impl<'a> Term<'a> {
    /// `j`, `j + c`, `c + j` or `j - c`, where `j` is a local variable and `c` is a number.
    fn of(e: &'a Expr) -> Option<Self> {
        let var = |e: &'a Expr| match e {
            Expr::Identifier(id) => Some(Self {
                name: id.name.as_ref(),
                local: id.local?.0,
                offset: 0,
            }),
            _ => None,
        };
        let number = |e: &Expr| match e {
            Expr::Number(n) => n.value.parse::<i128>().ok(),
            _ => None,
        };
        let Expr::BinaryOp(b) = e else {
            return var(e);
        };
        let (term, offset) = match b.op {
            BinaryOp::Add => match (var(&b.lhs), number(&b.rhs)) {
                (Some(t), Some(n)) => (t, n),
                _ => (var(&b.rhs)?, number(&b.lhs)?),
            },
            BinaryOp::Sub => (var(&b.lhs)?, number(&b.rhs)?.checked_neg()?),
            _ => return None,
        };
        Some(Self { offset, ..term })
    }

    /// `j#3+1`: the name, the local and the number. A row puts it in brackets.
    fn spell(&self) -> String {
        let Self {
            name,
            local,
            offset,
        } = self;
        match offset {
            0 => format!("{name}#{local}"),
            n if *n > 0 => format!("{name}#{local}+{n}"),
            n => format!("{name}#{local}{n}"),
        }
    }

    /// Reads the spelling of [`Self::spell`], without its brackets.
    fn parse(body: &'a str) -> Option<Self> {
        let (name, rest) = body.split_once('#')?;
        let digits = rest.find(['+', '-']).unwrap_or(rest.len());
        let offset = match &rest[digits..] {
            "" => 0,
            n => n.strip_prefix('+').unwrap_or(n).parse().ok()?,
        };
        Some(Self {
            name,
            local: rest[..digits].parse().ok()?,
            offset,
        })
    }

    fn display(&self) -> String {
        match self.offset {
            0 => self.name.to_string(),
            n if n > 0 => format!("{} + {n}", self.name),
            n => format!("{} - {}", self.name, n.unsigned_abs()),
        }
    }
}

/// One end of a range whose ends are not both numbers: a number, or a term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum End<'a> {
    Number(i128),
    Term(Term<'a>),
}

impl<'a> End<'a> {
    fn of(e: &'a Expr) -> Option<Self> {
        match e {
            Expr::Number(n) => n.value.parse().ok().map(Self::Number),
            _ => Term::of(e).map(Self::Term),
        }
    }

    fn spell(&self) -> String {
        match self {
            Self::Number(n) => n.to_string(),
            Self::Term(t) => t.spell(),
        }
    }

    fn parse(s: &'a str) -> Option<Self> {
        match s.contains('#') {
            true => Term::parse(s).map(Self::Term),
            false => s.parse().ok().map(Self::Number),
        }
    }

    fn display(&self) -> String {
        match self {
            Self::Number(n) => n.to_string(),
            Self::Term(t) => t.display(),
        }
    }
}

/// The rows that one level of a place holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Interval<'a> {
    /// From `start` up to `end`, without `end`.
    Rows { start: i128, end: i128 },
    /// The row that the term gives.
    Row(Term<'a>),
    /// From `start` up to `end`, without `end`, where an end is a term.
    Span { start: End<'a>, end: End<'a> },
}

impl Interval<'_> {
    fn of_rows(rows: Rows) -> Option<Self> {
        match rows {
            Rows::Any => None,
            Rows::Known { start, end } => Some(Self::Rows {
                start: start.into(),
                end: end.into(),
            }),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum Step<'a> {
    Field(&'a str),
    Index(Rows),
    /// The row that a variable gives. Only the borrow checker knows facts about the variable,
    /// so every other reader takes it as any row.
    At(Term<'a>),
    Range(RangeBox),
    /// A range with an end that a variable gives, on the first axis. As for [`Step::At`], only
    /// the borrow checker knows its rows.
    Span {
        start: End<'a>,
        end: End<'a>,
    },
    /// Further indices cannot narrow the part of the owner that this path borrows.
    Whole,
}

impl<'a> Step<'a> {
    fn of_index(index: &Expr) -> Step<'_> {
        match index {
            Expr::Range(r) => match (r.literal_ends(), End::of(&r.start), End::of(&r.end)) {
                (Some((a, b)), ..) => Step::Range(RangeBox::first_axis(Rows::known(a, b))),
                (None, Some(start), Some(end)) => Step::Span { start, end },
                _ => Step::Range(RangeBox::first_axis(Rows::Any)),
            },
            Expr::Number(n) => Step::Index(
                n.value
                    .parse()
                    .ok()
                    .and_then(Rows::single)
                    .unwrap_or(Rows::Any),
            ),
            _ => Term::of(index).map_or(Step::Index(Rows::Any), Step::At),
        }
    }

    fn spell(&self) -> String {
        match self {
            Self::Field(f) => (*f).to_owned(),
            Self::Index(Rows::Any) => "[?]".into(),
            Self::Index(Rows::Known { start, end }) if end - start == 1 => format!("[{start}]"),
            Self::Index(Rows::Known { start, end }) => format!("[{start}..{end}][?]"),
            Self::At(t) => format!("[{}]", t.spell()),
            Self::Range(axes) => axes.spell(),
            Self::Span { start, end } => format!("[{}..{}]", start.spell(), end.spell()),
            Self::Whole => "[*]".into(),
        }
    }

    /// The rows of the first axis that a step holds, or `None` for any row or for a field.
    fn interval(&self) -> Option<Interval<'a>> {
        match self {
            Self::Index(rows) => Interval::of_rows(*rows),
            Self::At(t) => Some(Interval::Row(*t)),
            Self::Range(axes) => Interval::of_rows(axes.first()),
            Self::Span { start, end } => Some(Interval::Span {
                start: *start,
                end: *end,
            }),
            Self::Field(_) | Self::Whole => None,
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
            if let (true, Some((start, end))) = (body.contains('#'), body.split_once("..")) {
                let (start, end) = (End::parse(start)?, End::parse(end)?);
                return Some(Self::Span { start, end });
            }
            if body.contains('#') {
                return Term::parse(body).map(Self::At);
            }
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

/// An end of a range in a place that a call summary names: a number, or a parameter of the
/// callee plus a number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SummaryEnd {
    Number(i128),
    Param { slot: usize, offset: i128 },
}

/// A step of a place that a call summary names: a field, or the rows `start..end` of the first
/// axis.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SummaryStep {
    Field(Symbol),
    Rows { start: SummaryEnd, end: SummaryEnd },
}

/// `end` at a call with the arguments `args`. An argument that is not a number or a variable
/// plus a number gives `None`.
fn end_at_call<'a>(end: &SummaryEnd, args: &'a [Expr]) -> Option<End<'a>> {
    match *end {
        SummaryEnd::Number(n) => Some(End::Number(n)),
        SummaryEnd::Param { slot, offset } => match End::of(args.get(slot)?)? {
            End::Number(n) => n.checked_add(offset).map(End::Number),
            End::Term(t) => Some(End::Term(Term {
                offset: t.offset.checked_add(offset)?,
                ..t
            })),
        },
    }
}

/// Push `step` of a call summary onto `path`, with the arguments `args` of the call in place of
/// the parameters. A range with an end that no argument gives as a number or a variable plus a
/// number holds any row.
pub fn push_summary_step<T: AsRef<str> + From<String>>(
    path: &mut Vec<T>,
    step: &SummaryStep,
    args: &[Expr],
) {
    let (start, end) = match step {
        SummaryStep::Field(f) => return push(path, Step::Field(f.as_ref())),
        SummaryStep::Rows { start, end } => (end_at_call(start, args), end_at_call(end, args)),
    };
    let step = match (start, end) {
        (Some(End::Number(a)), Some(End::Number(b))) => {
            let rows = match (u64::try_from(a), u64::try_from(b)) {
                (Ok(a), Ok(b)) => Rows::known(a, b),
                _ => Rows::Any,
            };
            Step::Range(RangeBox::first_axis(rows))
        }
        (Some(start), Some(end)) => Step::Span { start, end },
        _ => Step::Range(RangeBox::first_axis(Rows::Any)),
    };
    push(path, step);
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
    let last = path.last().map(|s| Step::parse(s.as_ref()));
    // An index after a range counts from the start of the range, and a term cannot say that.
    let step = match (&last, step) {
        (Some(Step::Range(_)), Step::At(_)) => Step::Index(Rows::Any),
        (Some(Step::Range(_) | Step::Span { .. }), Step::Span { .. }) => {
            Step::Range(RangeBox::first_axis(Rows::Any))
        }
        (_, step) => step,
    };
    // A row of a span, or a range in it, is somewhere in the span. The path has no step for
    // that, so the view of the span is a view of any row.
    let (last, step) = match (last, step) {
        (Some(Step::Span { .. }), Step::Index(_) | Step::At(_)) => {
            path.pop();
            (None, Step::Index(Rows::Any))
        }
        (Some(Step::Span { .. }), Step::Range(_)) => {
            path.pop();
            (None, Step::Range(RangeBox::first_axis(Rows::Any)))
        }
        (Some(Step::Span { .. }), Step::Span { .. }) => unreachable!("replaced above"),
        (last, step) => (last, step),
    };
    let step = match (last, step) {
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

/// The variable at the root of the place `e`, as `v` in `v[i].f` or in `*v`.
pub fn root_use(e: &Expr) -> Option<&crate::syntax::IdentifierExpr> {
    match e {
        Expr::Identifier(id) => Some(id),
        Expr::IndexAccess(ix) => root_use(&ix.base),
        Expr::MemberAccess(m) => root_use(&m.base),
        Expr::Dereference(d) => root_use(&d.expr),
        _ => None,
    }
}

/// The variable at the root of the place that the argument `arg` reborrows, as the root that
/// `TypeChecker::arg_reborrow_base` gives: `m` in `m`, `&m.slot` and `(&mut m) as *mut T`.
/// A place through `*` has none.
pub fn reborrow_base_use(arg: &Expr) -> Option<&crate::syntax::IdentifierExpr> {
    fn base(e: &Expr) -> Option<&crate::syntax::IdentifierExpr> {
        match e {
            Expr::Identifier(id) => Some(id),
            Expr::MemberAccess(m) => base(&m.base),
            Expr::IndexAccess(ix) => base(&ix.base),
            _ => None,
        }
    }
    match arg {
        Expr::AsCast(cast) => reborrow_base_use(&cast.expr),
        Expr::Borrow(b) => base(&b.expr),
        other => base(other),
    }
}

/// The variable at the root of `e`, as `TypeChecker::place_root_through` finds it, and whether
/// the place is behind a `*`: `c` and `true` in `&mut (*c).n`.
pub fn root_use_through(e: &Expr) -> Option<(&crate::syntax::IdentifierExpr, bool)> {
    match e {
        Expr::Identifier(id) => Some((id, false)),
        Expr::MemberAccess(m) => root_use_through(&m.base),
        Expr::IndexAccess(ix) => root_use_through(&ix.base),
        Expr::Borrow(b) => root_use_through(&b.expr),
        Expr::Dereference(d) => root_use_through(&d.expr).map(|(id, _)| (id, true)),
        _ => None,
    }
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

/// Can two paths from the same root reach any of the same memory? A row that a variable gives
/// can be any row here, so the flat lowering compares only rows that are numbers.
pub fn paths_may_alias<T: AsRef<str>>(a: &[T], b: &[T]) -> bool {
    paths_may_alias_with(a, b, &|_, _| false)
}

/// [`paths_may_alias`], where `disjoint` can show that two intervals of rows share no row.
/// Its first interval is from `a` and its second from `b`.
pub fn paths_may_alias_with<T: AsRef<str>>(
    a: &[T],
    b: &[T],
    disjoint: &dyn Fn(Interval<'_>, Interval<'_>) -> bool,
) -> bool {
    let apart = |x: Option<Interval<'_>>, y: Option<Interval<'_>>| match (x, y) {
        (Some(x), Some(y)) => disjoint(x, y),
        _ => false,
    };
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
            (Step::At(t), Step::At(u)) => {
                if apart(Some(Interval::Row(t)), Some(Interval::Row(u))) {
                    return false;
                }
            }
            (Step::At(t), Step::Index(q)) => {
                if apart(Some(Interval::Row(t)), Interval::of_rows(q)) {
                    return false;
                }
            }
            (Step::Index(q), Step::At(t)) => {
                if apart(Interval::of_rows(q), Some(Interval::Row(t))) {
                    return false;
                }
            }
            // Only two single indices advance to the same next dimension.
            (Step::Range(p), Step::Range(q)) => return p.overlaps(&q),
            (Step::Range(p), Step::Index(q)) | (Step::Index(q), Step::Range(p)) => {
                return p.first().overlaps(q);
            }
            (Step::At(t), Step::Range(p)) => {
                return !apart(Some(Interval::Row(t)), Interval::of_rows(p.first()));
            }
            (Step::Range(p), Step::At(t)) => {
                return !apart(Interval::of_rows(p.first()), Some(Interval::Row(t)));
            }
            (Step::Span { start, end }, other) => {
                return !apart(Some(Interval::Span { start, end }), other.interval());
            }
            (other, Step::Span { start, end }) => {
                return !apart(other.interval(), Some(Interval::Span { start, end }));
            }
        }
    }
    true
}

/// The terms in `path`: of the rows that variables give, and of the ends of ranges.
pub fn terms<T: AsRef<str>>(path: &[T]) -> Vec<Term<'_>> {
    let mut terms = Vec::new();
    for p in path {
        match Step::parse(p.as_ref()) {
            Step::At(t) => terms.push(t),
            Step::Span { start, end } => {
                for e in [start, end] {
                    if let End::Term(t) = e {
                        terms.push(t);
                    }
                }
            }
            _ => {}
        }
    }
    terms
}

/// Makes each row that a variable gives any row. A borrow that one pass of a loop leaves for the
/// next pass needs this: the same variable can hold another value in the next pass.
pub fn forget_terms<T: AsRef<str> + From<String>>(path: &mut [T]) {
    for p in path.iter_mut() {
        let any = match Step::parse(p.as_ref()) {
            Step::At(_) => Step::Index(Rows::Any),
            Step::Span { .. } => Step::Range(RangeBox::first_axis(Rows::Any)),
            _ => continue,
        };
        *p = T::from(any.spell());
    }
}

/// Print fields and indices as the programmer writes them, including tuple fields like `t.0`.
pub fn display_place<T: AsRef<str>>(root: &str, path: &[T]) -> String {
    let mut out = root.to_string();
    for p in path {
        let p = p.as_ref();
        match Step::parse(p) {
            Step::Whole => continue,
            Step::At(t) => out.push_str(&format!("[{}]", t.display())),
            Step::Span { start, end } => {
                out.push_str(&format!("[{}..{}]", start.display(), end.display()))
            }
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

    fn parse(input: &str) -> Expr {
        let tokens = crate::lexer::Lexer::new(input).tokenize();
        (crate::parser::Parser::new(&tokens, input).parse_expr()).expect("an expression")
    }

    #[test]
    fn a_root_use_is_the_root_that_the_name_forms_give() {
        use crate::hir::TypeChecker;
        let args = [
            "m",
            "&m.slot",
            "&mut m[1].f",
            "(&mut m) as *mut u8",
            "*p",
            "&mut *c",
            "&mut (*c).n",
            "f(m)",
            "&5",
        ];
        for arg in args {
            let e = parse(arg);
            assert_eq!(
                reborrow_base_use(&e).map(|id| id.name.to_string()),
                TypeChecker::arg_reborrow_base(&e).map(|(root, _)| root),
                "{arg}"
            );
            assert_eq!(
                root_use_through(&e).map(|(id, behind)| (id.name.clone(), behind)),
                TypeChecker::place_root_through(&e),
                "{arg}"
            );
        }
    }

    #[test]
    fn the_elements_place_is_apart_from_every_field() {
        let elements = crate::syntax::StructElements::PATH;
        let range = path(&[elements, "[0..4]"]);
        assert!(!paths_may_alias(&range, &path(&["data", "[0]"])));
        assert!(!paths_may_alias(&range, &path(&["len"])));
        assert!(!paths_may_alias(&range, &path(&[elements, "[4..8]"])));
        assert!(paths_may_alias(&range, &path(&[elements, "[2..6]"])));
        assert!(paths_may_alias(&range, &Vec::<String>::new()));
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

    fn term(name: &str, local: u32, offset: i128) -> Term<'_> {
        Term {
            name,
            local,
            offset,
        }
    }

    #[test]
    fn a_row_that_a_variable_gives_names_the_variable() {
        for (spelling, t, shown) in [
            ("[j#3]", term("j", 3, 0), "q[j]"),
            ("[j#3+2]", term("j", 3, 2), "q[j + 2]"),
            ("[j#3-1]", term("j", 3, -1), "q[j - 1]"),
        ] {
            assert_eq!(Step::At(t).spell(), spelling);
            assert_eq!(Step::parse(spelling), Step::At(t));
            assert_eq!(display_place("q", &path(&[spelling])), shown);
        }
    }

    #[test]
    fn an_index_is_a_term_when_it_is_a_variable_plus_a_number() {
        use crate::syntax::{BinaryOpExpr, IdentifierExpr, LocalId, NumberExpr, Span};
        let var = |name: &str, local: Option<u32>| {
            Expr::Identifier(IdentifierExpr {
                name: name.into(),
                span: Span::default(),
                local: local.map(LocalId),
            })
        };
        let number = |n: &str| Expr::Number(NumberExpr::new(n.to_string(), None, Span::default()));
        let op = |lhs: Expr, op: BinaryOp, rhs: Expr| {
            Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(lhs),
                op,
                rhs: Box::new(rhs),
                span: Span::default(),
                operand_ty: None,
            })
        };
        let j = || var("j", Some(3));
        for (index, spelling) in [
            (j(), "[j#3]"),
            (op(j(), BinaryOp::Add, number("1")), "[j#3+1]"),
            (op(number("1"), BinaryOp::Add, j()), "[j#3+1]"),
            (op(j(), BinaryOp::Sub, number("2")), "[j#3-2]"),
            (op(j(), BinaryOp::Mul, number("2")), "[?]"),
            (op(j(), BinaryOp::Add, var("k", Some(4))), "[?]"),
            (
                op(
                    op(j(), BinaryOp::Add, number("1")),
                    BinaryOp::Add,
                    number("1"),
                ),
                "[?]",
            ),
            (var("j", None), "[?]"),
        ] {
            let mut p: Vec<String> = Vec::new();
            push_index(&mut p, &index);
            assert_eq!(p, [spelling], "{index:?}");
        }
    }

    #[test]
    fn only_the_checker_compares_rows_that_variables_give() {
        // The flat lowering has no facts, so a term can be any row.
        assert!(paths_may_alias(&path(&["[j#3]"]), &path(&["[0..4]"])));
        assert!(paths_may_alias(&path(&["[j#3]"]), &path(&["[k#4]"])));
        assert!(!paths_may_alias(
            &path(&["[j#3]", "[0]"]),
            &path(&["[k#4]", "[1]"])
        ));
        // `disjoint` gets an interval from each place, the first from the first place.
        let apart = |a: Interval<'_>, b: Interval<'_>| {
            assert_eq!(a, Interval::Row(term("j", 3, 1)));
            assert!(matches!(
                b,
                Interval::Rows { start: 0, end: 4 } | Interval::Row(Term { name: "k", .. })
            ));
            true
        };
        for other in ["[0..4]", "[0..4][?]", "[k#4]"] {
            assert!(
                !paths_may_alias_with(&path(&["[j#3+1]"]), &path(&[other]), &apart),
                "{other}"
            );
        }
        // A row that is not known is never apart.
        for other in ["[?]", "[..]"] {
            assert!(paths_may_alias_with(
                &path(&["[j#3+1]"]),
                &path(&[other]),
                &|_, _| true
            ));
        }
    }

    #[test]
    fn a_term_after_a_range_is_any_row_of_the_range() {
        assert_eq!(
            join_paths(&path(&["[1..3]"]), &path(&["[j#3]"])),
            ["[1..3][?]"]
        );
        assert_eq!(terms(&path(&["x", "[j#3-1]", "[0]"])), [term("j", 3, -1)]);
        let mut p = path(&["[j#3]", "[0]"]);
        forget_terms(&mut p);
        assert_eq!(p, ["[?]", "[0]"]);
    }

    #[test]
    fn a_range_with_a_variable_end_names_its_ends() {
        let k = End::Term(term("k", 5, 0));
        for (spelling, step, shown) in [
            (
                "[0..k#5]",
                Step::Span {
                    start: End::Number(0),
                    end: k,
                },
                "q[0..k]",
            ),
            (
                "[k#5..n#6-1]",
                Step::Span {
                    start: k,
                    end: End::Term(term("n", 6, -1)),
                },
                "q[k..n - 1]",
            ),
        ] {
            assert_eq!(step.spell(), spelling);
            assert_eq!(Step::parse(spelling), step);
            assert_eq!(display_place("q", &path(&[spelling])), shown);
        }
        assert_eq!(
            terms(&path(&["[k#5..n#6-1]"])),
            [term("k", 5, 0), term("n", 6, -1)]
        );
        let mut p = path(&["[0..k#5]", "[0]"]);
        forget_terms(&mut p);
        assert_eq!(p, ["[..]", "[0]"]);
    }

    #[test]
    fn a_range_with_a_variable_end_holds_any_row_for_what_comes_after_it() {
        for (inner, expected) in [
            ("[1]", "[?]"),
            ("[j#3]", "[?]"),
            ("[0..1]", "[..]"),
            ("[0..j#3]", "[..]"),
        ] {
            assert_eq!(
                join_paths(&path(&["[0..k#5]"]), &path(&[inner])),
                [expected]
            );
        }
        assert_eq!(
            join_paths(&path(&["[1..3]"]), &path(&["[0..k#5]"])),
            ["[..]"]
        );
    }

    #[test]
    fn only_the_checker_compares_ranges_with_variable_ends() {
        for other in ["[5..8]", "[5]", "[j#3]", "[k#5..n#6]"] {
            assert!(
                paths_may_alias(&path(&["[0..k#5]"]), &path(&[other])),
                "{other}"
            );
        }
        let apart = |a: Interval<'_>, b: Interval<'_>| {
            assert!(matches!(a, Interval::Span { .. }));
            assert!(!matches!(b, Interval::Span { .. }));
            true
        };
        for other in ["[5..8]", "[5]", "[j#3]", "[5..8][?]"] {
            assert!(
                !paths_may_alias_with(&path(&["[0..k#5]"]), &path(&[other]), &apart),
                "{other}"
            );
        }
        // A range that is not known is never apart.
        for other in ["[..]", "[?]"] {
            assert!(paths_may_alias_with(
                &path(&["[0..k#5]"]),
                &path(&[other]),
                &|_, _| true
            ));
        }
    }
}
