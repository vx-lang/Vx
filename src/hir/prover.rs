//===- prover.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Formal verification prover integration. Handles symbolic execution and Z3 validation.
//
//===----------------------------------------------------------------------===//

mod bits;
mod ranges;

use crate::hir::vx_solver::{fnv1a, QUERIES_FOLDER};
use crate::syntax::*;
use std::io::Write;
use std::process::{Command, Stdio};

/// The integer type of an expression, and whether its range is a fact.
pub type IntTypeOf<'a> = &'a dyn Fn(&Expr) -> Option<(ElementType, bool)>;

/// The value of each name of the program that a solver found, such as `("p", "-3")`.
pub type Values = Vec<(String, String)>;

/// The start of the name of a function of the solver, such as `$fn:square`. Only a function that
/// writes only its own variables, and takes and returns integers, has one. A call `square(i)` of it
/// gives the fact `$call_0 == $fn:square(i)`. No program can write the name.
pub(crate) const FUNCTION_PREFIX: &str = "$fn:";

#[derive(Clone)]
pub struct SmtProver {
    assertions: Vec<String>,
    /// Sorted, so that one program gives z3 the same query in every run. A step limit gives the
    /// same answer only for the same query.
    declarations: std::collections::BTreeSet<String>,
    /// The integer type of each declared name whose range is a fact.
    ranges: std::collections::HashMap<String, ElementType>,
    /// Whether a fact multiplies two values that are not constants, or divides by one. Only then
    /// does the query need nonlinear arithmetic (QF_NIA), which is much slower.
    nonlinear: bool,
    /// The sort of each name that a fact uses as a number or as a condition.
    sorts: std::collections::HashMap<String, Sort>,
    /// Pairs of names that `==` or `!=` compares, so that they have the same sort.
    same_sort: Vec<(String, String)>,
    /// The name of the unknown value of each operation that has no value for some operands, by
    /// the kind and the text of the operation: a `usize` operation that overflows, a cast to
    /// `usize` that does not fit, and a division or a remainder by 0.
    undefined_names: std::collections::HashMap<String, String>,
    /// The bit-vector form of each fact that has one.
    bits: bits::BitFacts,
    /// The goal has only a bit-vector form, so the query has the logic QF_BV.
    bit_goal: bool,
    /// A fact has only a bit-vector form. A goal that the integer query does not prove is then
    /// asked again with the logic QF_BV.
    bit_facts: bool,
    /// The goal has a bit-vector form.
    goal_has_bits: bool,
    /// The name of each element that a fact reads, by its base and the SMT terms of its indexes:
    /// `|a[i][j]|` is the element `(i, j)` of `|a|`. Equal indexes read one element.
    elements: std::collections::BTreeMap<String, std::collections::BTreeMap<Vec<String>, String>>,
    /// The names that the program wrote, such as `|p|`, `|s.len|` or `|a[i]|`. The names that vxc
    /// made, such as `|$call_0|` or `|remainder.undefined.0|`, are not in it.
    program_names: std::collections::BTreeSet<String>,
    /// For each function of the solver, such as `|$fn:square|`: its number of parameters, and each
    /// fact `$call_N == f(..)` that names it.
    functions: std::collections::BTreeMap<String, (usize, Vec<String>)>,
    /// The linear form of each index of an element, by its SMT term. Two elements whose indexes
    /// can never be equal need no fact that they are one.
    index_forms:
        std::collections::HashMap<String, crate::hir::check::range_quantifiers::LinearForm>,
    /// How many times each assertion is in `assertions`, so that `has_fact` needs no search.
    assertion_counts: rustc_hash::FxHashMap<String, usize>,
    // The changes that `rollback` undoes, in the order they were made.
    /// Each name that `declarations` did not have before.
    added_declarations: Vec<String>,
    /// Each change of `ranges`: the name and its range before.
    range_undo: Vec<(String, Option<ElementType>)>,
    /// Each name that `sorts` did not have before.
    added_sorts: Vec<String>,
    /// Each key that `undefined_names` did not have before.
    added_undefined_names: Vec<String>,
    /// Each change of `elements`: the base, the indexes and the element name before.
    element_undo: Vec<(String, Vec<String>, Option<String>)>,
    /// Each name that `program_names` did not have before.
    added_program_names: Vec<String>,
    /// Each fact added to `functions`: the function name, and whether the entry was created.
    added_function_facts: Vec<(String, bool)>,
    /// Each key that `index_forms` did not have before.
    added_index_forms: Vec<String>,
}

/// The size of an `SmtProver` at one moment. `SmtProver::rollback` goes back to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProverCheckpoint {
    assertions_len: usize,
    added_declarations_len: usize,
    range_undo_len: usize,
    added_sorts_len: usize,
    same_sort_len: usize,
    added_undefined_names_len: usize,
    element_undo_len: usize,
    added_program_names_len: usize,
    added_function_facts_len: usize,
    added_index_forms_len: usize,
    bits: bits::BitCheckpoint,
    nonlinear: bool,
    bit_goal: bool,
    bit_facts: bool,
    goal_has_bits: bool,
}

/// Why `SmtProver::prove` gave no answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProveError {
    /// No solver could start, so each proof of the compile fails in the same way.
    NoSolver(String),
    /// The solver gave no answer to this query.
    NoAnswer(String),
}

impl std::fmt::Display for ProveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProveError::NoSolver(why) | ProveError::NoAnswer(why) => f.write_str(why),
        }
    }
}

/// The SMT sort of a term. A name that no fact uses as a condition is an `Int`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sort {
    Int,
    Bool,
}

/// Checks that a term of sort `have` can stand where a term of sort `want` is expected.
fn expect(want: Option<Sort>, have: Sort) -> Result<(), String> {
    match want {
        Some(w) if w != have => Err(match have {
            Sort::Int => "a number where a condition is expected".to_string(),
            Sort::Bool => "a condition where a number is expected".to_string(),
        }),
        _ => Ok(()),
    }
}

/// The most work z3 may do on one query. It counts steps, not seconds, so a proof that passes on
/// one machine passes on every machine with the same z3. A proof in the tests needs at most about
/// 6,000 steps, and any query at most about 250,000. A million steps took 0.5 to 2 seconds.
const Z3_STEP_LIMIT: u64 = 1_000_000;

impl SmtProver {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            assertions: Vec::new(),
            declarations: std::collections::BTreeSet::new(),
            ranges: std::collections::HashMap::new(),
            nonlinear: false,
            sorts: std::collections::HashMap::new(),
            same_sort: Vec::new(),
            undefined_names: std::collections::HashMap::new(),
            bits: bits::BitFacts::default(),
            bit_goal: false,
            bit_facts: false,
            goal_has_bits: false,
            elements: std::collections::BTreeMap::new(),
            program_names: std::collections::BTreeSet::new(),
            functions: std::collections::BTreeMap::new(),
            index_forms: std::collections::HashMap::new(),
            assertion_counts: Default::default(),
            added_declarations: Vec::new(),
            range_undo: Vec::new(),
            added_sorts: Vec::new(),
            added_undefined_names: Vec::new(),
            element_undo: Vec::new(),
            added_program_names: Vec::new(),
            added_function_facts: Vec::new(),
            added_index_forms: Vec::new(),
        }
    }

    pub fn checkpoint(&self) -> ProverCheckpoint {
        ProverCheckpoint {
            assertions_len: self.assertions.len(),
            added_declarations_len: self.added_declarations.len(),
            range_undo_len: self.range_undo.len(),
            added_sorts_len: self.added_sorts.len(),
            same_sort_len: self.same_sort.len(),
            added_undefined_names_len: self.added_undefined_names.len(),
            element_undo_len: self.element_undo.len(),
            added_program_names_len: self.added_program_names.len(),
            added_function_facts_len: self.added_function_facts.len(),
            added_index_forms_len: self.added_index_forms.len(),
            bits: self.bits.checkpoint(),
            nonlinear: self.nonlinear,
            bit_goal: self.bit_goal,
            bit_facts: self.bit_facts,
            goal_has_bits: self.goal_has_bits,
        }
    }

    /// Undoes each change since `cp`, so that the prover holds what it held at `cp`.
    pub fn rollback(&mut self, cp: ProverCheckpoint) {
        assert!(
            cp.assertions_len <= self.assertions.len()
                && cp.added_declarations_len <= self.added_declarations.len()
                && cp.range_undo_len <= self.range_undo.len()
                && cp.added_sorts_len <= self.added_sorts.len()
                && cp.same_sort_len <= self.same_sort.len()
                && cp.added_undefined_names_len <= self.added_undefined_names.len()
                && cp.element_undo_len <= self.element_undo.len()
                && cp.added_program_names_len <= self.added_program_names.len()
                && cp.added_function_facts_len <= self.added_function_facts.len()
                && cp.added_index_forms_len <= self.added_index_forms.len(),
            "a rollback of the prover to a later checkpoint"
        );
        for assertion in self.assertions.drain(cp.assertions_len..) {
            let count =
                (self.assertion_counts.get_mut(&assertion)).expect("each assertion is counted");
            *count -= 1;
            if *count == 0 {
                self.assertion_counts.remove(&assertion);
            }
        }
        for name in self.added_declarations.drain(cp.added_declarations_len..) {
            self.declarations.remove(&name);
        }
        for (name, old) in self.range_undo.drain(cp.range_undo_len..).rev() {
            match old {
                Some(ty) => self.ranges.insert(name, ty),
                None => self.ranges.remove(&name),
            };
        }
        for name in self.added_sorts.drain(cp.added_sorts_len..) {
            self.sorts.remove(&name);
        }
        self.same_sort.truncate(cp.same_sort_len);
        for key in self
            .added_undefined_names
            .drain(cp.added_undefined_names_len..)
        {
            self.undefined_names.remove(&key);
        }
        for (base, index, old) in self.element_undo.drain(cp.element_undo_len..).rev() {
            let elements = self.elements.get_mut(&base).expect("a base with elements");
            match old {
                Some(name) => {
                    elements.insert(index, name);
                }
                None => {
                    elements.remove(&index);
                    if elements.is_empty() {
                        self.elements.remove(&base);
                    }
                }
            }
        }
        for name in self.added_program_names.drain(cp.added_program_names_len..) {
            self.program_names.remove(&name);
        }
        for (f, created) in self
            .added_function_facts
            .drain(cp.added_function_facts_len..)
            .rev()
        {
            let (_, facts) = self
                .functions
                .get_mut(&f)
                .expect("a function with recorded facts");
            facts.pop().expect("a recorded function fact");
            if created {
                assert!(facts.is_empty(), "a function removed before its first fact");
                self.functions.remove(&f);
            }
        }
        for key in self.added_index_forms.drain(cp.added_index_forms_len..) {
            self.index_forms.remove(&key);
        }
        self.bits.rollback(cp.bits);
        self.nonlinear = cp.nonlinear;
        self.bit_goal = cp.bit_goal;
        self.bit_facts = cp.bit_facts;
        self.goal_has_bits = cp.goal_has_bits;
    }

    fn record_program_name(&mut self, name: String) {
        if self.program_names.insert(name.clone()) {
            self.added_program_names.push(name);
        }
    }

    fn push_assertion(&mut self, smt: String) {
        *self.assertion_counts.entry(smt.clone()).or_default() += 1;
        self.assertions.push(smt);
    }

    /// Declares `name`, quoted so that it cannot be an SMT keyword such as `_` or `mod`, and
    /// notes its sort when the place of the name tells it.
    /// Each `_` gets a name of its own: `let _ = a; let _ = b;` says nothing about `a == b`.
    fn name(&mut self, name: &str, want: Option<Sort>) -> Result<String, String> {
        let name = match name {
            "_" => format!("|discarded.{}|", self.declarations.len()),
            _ => format!("|{}|", name.replace('|', "")),
        };
        if self.declarations.insert(name.clone()) {
            self.added_declarations.push(name.clone());
        }
        if let Some(sort) = want {
            match self.sorts.entry(name.clone()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(sort);
                    self.added_sorts.push(name.clone());
                }
                std::collections::hash_map::Entry::Occupied(entry) if *entry.get() != sort => {
                    return Err(format!("`{name}`, which is both a number and a condition"));
                }
                std::collections::hash_map::Entry::Occupied(_) => {}
            }
        }
        Ok(name)
    }

    /// The sort of each declared name: the sort that a fact gives it or a name that `==`
    /// compares it with, and `Int` when no fact tells.
    fn resolve_sorts(&self) -> Result<std::collections::HashMap<String, Sort>, String> {
        let mut sorts = self.sorts.clone();
        loop {
            let mut changed = false;
            for (a, b) in &self.same_sort {
                match (sorts.get(a).copied(), sorts.get(b).copied()) {
                    (Some(x), None) => {
                        sorts.insert(b.clone(), x);
                        changed = true;
                    }
                    (None, Some(y)) => {
                        sorts.insert(a.clone(), y);
                        changed = true;
                    }
                    (Some(x), Some(y)) if x != y => {
                        return Err(format!("`{a} == {b}` compares a number with a condition"));
                    }
                    _ => {}
                }
            }
            if !changed {
                return Ok(sorts);
            }
        }
    }

    /// Whether the facts and the negation of the goal have a solution (`sat`). Then the goal of the
    /// proof does not hold.
    pub fn prove(&self) -> Result<bool, ProveError> {
        Ok(self.solve(false)?.is_some())
    }

    /// `prove`, for a goal that the program needs: `None` when the goal holds. For `sat`, the
    /// values that the solver found for the names of the program. vxc checked that they make each
    /// fact true and the goal false.
    pub fn counterexample(&self) -> Result<Option<Values>, ProveError> {
        self.solve(true)
    }

    /// `None` for `unsat`. For `sat`, with `values`, the values of the names of the program.
    fn solve(&self, values: bool) -> Result<Option<Values>, ProveError> {
        let folder = std::env::var_os(QUERIES_FOLDER);
        let folder = folder.as_deref().map(std::path::Path::new);
        // The values of a bit-vector query are bits, which do not tell their sign.
        if self.bit_goal {
            return self.prove_and_save(folder, true, false);
        }
        // The integer query left out each fact that has only a bit-vector form, so its values can
        // make such a fact false.
        let answer = self.prove_in_range_and_save(folder, values && !self.bit_facts);
        if self.bit_facts && self.goal_has_bits && answer != Ok(None) {
            if let Ok(None) = self.prove_and_save(folder, true, false) {
                return Ok(None);
            }
        }
        answer
    }

    /// The names of the program in `get_value`, the reply to `get-value`, with their values, in
    /// the order in which the facts first use them.
    fn program_values(&self, get_value: &str) -> Values {
        use crate::hir::smt_check::{parse_values, Value};
        let model = parse_values(get_value)
            .unwrap_or_else(|e| panic!("vxc checked these values, and cannot read them: {e}"));
        let mut seen = std::collections::BTreeSet::new();
        let mut values = Values::new();
        for symbol in self.assertions.iter().flat_map(|a| quoted_symbols(a)) {
            if !self.program_names.contains(symbol) || !seen.insert(symbol) {
                continue;
            }
            let name = &symbol[1..symbol.len() - 1];
            let value = match model.get(name) {
                Some(Value::Int(v)) => v.to_string(),
                Some(Value::Bits(b)) if b.len() == 1 => b[0].to_string(),
                _ => continue,
            };
            values.push((program_name(name), value));
        }
        values
    }

    /// The declarations and the assertions of the query. Each numbered name gets the number of
    /// `renumbering`, and the declarations are in the order of their names. With `in_range`, each
    /// wrap or check whose operand the facts keep in range is its operand, as `ranges` says.
    fn script_body(&self, in_range: bool) -> Result<String, String> {
        let sorts = self.resolve_sorts()?;
        let assertions: Vec<String> = (self.assertions.iter().cloned())
            .chain(self.equal_index_facts())
            .chain(self.equal_value_facts(&sorts))
            .collect();
        // The facts `$call_N == f(..)` come last. The solver gives a name the term of the first
        // fact `name == term`, so `$call_0 == x` from an `ensures` still makes `$call_0` be `x`.
        let applications = self
            .applied()
            .flat_map(|(_, (_, facts))| facts.iter().cloned());
        let assertions: Vec<String> = assertions.into_iter().chain(applications).collect();
        let declared: Vec<(String, i128, i128)> = self
            .ranges
            .iter()
            .filter_map(|(name, ty)| {
                let (lo, hi) = int_bounds(ty)?;
                Some((name.clone(), lo, hi))
            })
            .collect();
        let assertions = match in_range {
            true => ranges::without_wraps_that_stay_in_range(&assertions, &declared),
            false => assertions,
        };
        let names = renumbering(&self.declarations, &assertions);
        let mut declarations: Vec<(String, &String)> = self
            .declarations
            .iter()
            .map(|d| (names.get(d).cloned().unwrap_or_else(|| d.clone()), d))
            .collect();
        declarations.sort();
        let mut body = String::new();
        for (f, (params, _)) in self.applied() {
            let ints = vec!["Int"; *params].join(" ");
            body.push_str(&format!("(declare-fun {f} ({ints}) Int)\n"));
        }
        for (decl, old) in &declarations {
            if sorts.get(*old) == Some(&Sort::Bool) {
                body.push_str(&format!("(declare-const {decl} Bool)\n"));
                continue;
            }
            body.push_str(&format!("(declare-const {} Int)\n", decl));
            if let Some((lo, hi)) = self.ranges.get(*old).and_then(int_range) {
                body.push_str(&format!("(assert (<= {lo} {decl} {hi}))\n"));
            }
        }
        for assertion in &assertions {
            body.push_str(&format!("(assert {})\n", rename(assertion, &names)));
        }
        Ok(body)
    }

    /// `solve`, which also writes the query to `folder` when there is one. For `sat` with
    /// `values`, the values of the names of the program, and an empty list without `values`.
    fn prove_and_save(
        &self,
        folder: Option<&std::path::Path>,
        bits: bool,
        values: bool,
    ) -> Result<Option<Values>, ProveError> {
        let body = if bits {
            self.bits.body()
        } else {
            self.script_body(false).map_err(ProveError::NoAnswer)?
        };
        self.ask_and_save(folder, &body, bits, values)
    }

    /// The integer query, first with each wrap that stays in range as its operand. That query is
    /// often much shorter to solve. Its answer stands when it is `unsat`. Else the query as it is
    /// gives the answer, so that the values of a `sat` answer make each fact of the query true.
    fn prove_in_range_and_save(
        &self,
        folder: Option<&std::path::Path>,
        values: bool,
    ) -> Result<Option<Values>, ProveError> {
        let body = self.script_body(false).map_err(ProveError::NoAnswer)?;
        let in_range = self.script_body(true).map_err(ProveError::NoAnswer)?;
        if in_range != body && self.ask_and_save(folder, &in_range, false, false) == Ok(None) {
            return Ok(None);
        }
        self.ask_and_save(folder, &body, false, values)
    }

    fn ask_and_save(
        &self,
        folder: Option<&std::path::Path>,
        body: &str,
        bits: bool,
        values: bool,
    ) -> Result<Option<Values>, ProveError> {
        let body = body.to_string();

        use crate::hir::vx_solver::{Answer, Choice};
        let logic = match (bits, self.nonlinear, self.applied().next().is_none()) {
            (true, _, _) => "QF_BV",
            (false, true, true) => "QF_NIA",
            (false, false, true) => "QF_LIA",
            (false, true, false) => "QF_UFNIA",
            (false, false, false) => "QF_UFLIA",
        };
        let z3_script = format!(
            "(set-option :rlimit {Z3_STEP_LIMIT})\n(set-logic {logic})\n{body}(check-sat)\n"
        );
        let status = |answer: &Result<Option<String>, String>| match answer {
            Ok(Some(_)) => "sat",
            Ok(None) => "unsat",
            Err(_) => "unknown",
        };
        let start = std::time::Instant::now();
        let choice = crate::hir::vx_solver::choice();
        let (script, answer, steps) = match choice {
            Choice::Vx => prove_with_vx(logic, &body)?,
            Choice::Z3 | Choice::Both => {
                let (script, answer) = prove_with_z3(&z3_script)?;
                (script, answer.map(|sat| sat.then(String::new)), None)
            }
        };
        let time = start.elapsed();
        // With both solvers, the solver written in Vx answers too, and the answer of z3 stands.
        let mut vx_call = None;
        if choice == Choice::Both {
            let start = std::time::Instant::now();
            let (vx_script, vx, vx_steps) = ask_vx(logic, &body)?;
            let vx_time = start.elapsed();
            if let Some(report) = crate::hir::vx_solver::disagreement(
                "the prover",
                answer.as_ref().ok().map(Option::is_some),
                &vx,
            ) {
                crate::hir::vx_solver::report_disagreement(&report, &vx_script);
            }
            let vx_status = match vx {
                Ok(Answer::Sat(_)) => "sat",
                Ok(Answer::Unsat) => "unsat",
                Ok(Answer::Unknown) => "unknown",
                Err(_) => "rejected",
            };
            vx_call = Some((vx_status, vx_time, vx_steps));
        }
        if let Some(folder) = folder {
            save_query(folder, &script, status(&answer), time, steps, vx_call);
        }
        let Some(get_value) = answer.map_err(ProveError::NoAnswer)? else {
            return Ok(None);
        };
        if !values {
            return Ok(Some(Values::new()));
        }
        let get_value = match choice {
            Choice::Vx => Some(get_value),
            Choice::Z3 | Choice::Both => z3_values(&z3_script, logic, &body)?,
        };
        Ok(Some(
            get_value.map_or_else(Values::new, |v| self.program_values(&v)),
        ))
    }

    /// Add `expr` as a fact. `type_of` gives an expression's integer type, so that the prover knows
    /// the width of an operation on it, and its range.
    /// A fact with no integer form leaves no name of its partial form in the integer query.
    pub fn add_constraint(&mut self, expr: &Expr, type_of: IntTypeOf) -> Result<(), String> {
        let cp = self.checkpoint();
        if let Some((f, params)) = application_fact(expr) {
            let smt = match self.lower_expr(expr, type_of, None, Some(Sort::Bool)) {
                Ok(smt) => smt,
                Err(why) => {
                    self.rollback(cp);
                    return Err(why);
                }
            };
            let created = !self.functions.contains_key(&f);
            let entry = self
                .functions
                .entry(f.clone())
                .or_insert((params, Vec::new()));
            if !entry.1.contains(&smt) {
                entry.1.push(smt);
                self.added_function_facts.push((f, created));
            }
            return Ok(());
        }
        match self.lower_expr(expr, type_of, None, Some(Sort::Bool)) {
            Ok(smt_expr) => {
                // A fact with no bit-vector form only stays out of the queries that have that
                // logic.
                let _ = self.bits.add(expr, type_of);
                self.push_assertion(smt_expr);
                Ok(())
            }
            Err(why) => {
                self.rollback(cp);
                if self.bits.add(expr, type_of).is_err() {
                    return Err(why);
                }
                self.bit_facts = true;
                Ok(())
            }
        }
    }

    /// The functions of the solver that the query declares, with their facts `$call_N == f(..)`. A
    /// function with one such fact says nothing about its call, so the query leaves it out.
    fn applied(&self) -> impl Iterator<Item = (&String, &(usize, Vec<String>))> {
        self.functions
            .iter()
            .filter(|(_, (_, facts))| facts.len() >= 2)
    }

    /// Adds the condition `expr`, the negation of the goal of the proof. When it has no integer
    /// form, but has a bit-vector form, the query has the logic QF_BV and the bit-vector form of
    /// each fact. A goal with both forms gets the integer query first.
    pub fn add_goal(&mut self, expr: &Expr, type_of: IntTypeOf) -> Result<(), String> {
        let cp = self.checkpoint();
        match self.lower_expr(expr, type_of, None, Some(Sort::Bool)) {
            Ok(smt_expr) => {
                self.goal_has_bits = self.bits.add(expr, type_of).is_ok();
                self.push_assertion(smt_expr);
                Ok(())
            }
            Err(why) => {
                self.rollback(cp);
                if self.bits.add(expr, type_of).is_err() {
                    return Err(why);
                }
                self.goal_has_bits = true;
                self.bit_goal = true;
                Ok(())
            }
        }
    }

    /// The SMT term of the value `expr`, for a goal that the caller builds.
    pub fn lower_term(&mut self, expr: &Expr, type_of: IntTypeOf) -> Result<String, String> {
        self.lower_expr(expr, type_of, None, None)
    }

    /// Adds `smt`, a term that the caller built from `lower_term`, as a fact.
    pub fn add_smt(&mut self, smt: String) {
        self.push_assertion(smt);
    }

    /// The text of the integer query and of the bit-vector query, and the flags that choose the
    /// logic, so that a test can compare two provers.
    #[cfg(test)]
    pub(crate) fn query_for_tests(&self) -> String {
        let index_forms: std::collections::BTreeMap<&String, _> = self.index_forms.iter().collect();
        format!(
            "{:?}\n{:?}\n{}\n{:?}\n{:?}\n{:?}\n{:?}",
            self.script_body(false),
            self.script_body(true),
            self.bits.body(),
            self.program_names,
            self.functions,
            index_forms,
            (
                self.nonlinear,
                self.bit_goal,
                self.bit_facts,
                self.goal_has_bits
            )
        )
    }

    /// Whether `smt`, a term that the caller built from `lower_term`, is one of the facts.
    pub fn has_fact(&self, smt: &str) -> bool {
        self.assertion_counts.contains_key(smt)
    }

    /// For each two elements of one base, `i == j => a[i] == a[j]`, and for two dimensions
    /// `i == k && j == l => a[i][j] == a[k][l]`. A write to a variable ends each fact that names
    /// it, so the elements of one base in a query are of one value of it. Two different constants
    /// are never equal, so their elements need no fact.
    fn equal_index_facts(&self) -> Vec<String> {
        let mut facts = Vec::new();
        for elements in self.elements.values() {
            let elements: Vec<(&Vec<String>, &String)> = elements.iter().collect();
            for (k, (i, a)) in elements.iter().enumerate() {
                for (j, b) in &elements[k + 1..] {
                    if a == b || i.len() != j.len() {
                        continue;
                    }
                    let never = |x: &String, y: &String| match (
                        self.index_forms.get(x),
                        self.index_forms.get(y),
                    ) {
                        (Some(a), Some(b)) => {
                            crate::hir::check::range_quantifiers::never_equal(a, b)
                        }
                        _ => false,
                    };
                    if i.iter().zip(j.iter()).any(|(x, y)| x != y && never(x, y)) {
                        continue;
                    }
                    if let Some(same) = same_indexes(i, j) {
                        facts.push(format!("(=> {} (= {a} {b}))", all_of(same)));
                    }
                }
            }
        }
        facts
    }

    /// For two bases that facts `a == b` make equal, `i == k => a[i] == b[k]`: equal values have
    /// equal elements. `let b = a;` gives `b == a`, and then `b[1]` is `a[1]`. Only a fact that is
    /// one equality of two names counts. The integer that stands for a tensor says nothing about
    /// its elements, so the solver can find `a == b` from other facts when `a` and `b` differ.
    fn equal_value_facts(&self, sorts: &std::collections::HashMap<String, Sort>) -> Vec<String> {
        let mut first: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
        fn class<'s>(
            first: &std::collections::HashMap<&'s str, &'s str>,
            name: &'s str,
        ) -> &'s str {
            let mut name = name;
            while let Some(next) = first.get(name).filter(|n| **n != name) {
                name = next;
            }
            name
        }
        for (x, y) in self
            .assertions
            .iter()
            .filter_map(|a| equality_of_two_names(a))
        {
            let (x, y) = (class(&first, x), class(&first, y));
            if x != y {
                first.insert(x.max(y), x.min(y));
            }
        }
        let sort = |name: &str| sorts.get(name).copied().unwrap_or(Sort::Int);
        let bases: Vec<_> = self.elements.iter().collect();
        let mut facts = Vec::new();
        for (k, (a, a_elements)) in bases.iter().enumerate() {
            for (b, b_elements) in &bases[k + 1..] {
                if class(&first, a.as_str()) != class(&first, b.as_str()) {
                    continue;
                }
                for (i, x) in a_elements.iter() {
                    for (j, y) in b_elements.iter() {
                        if i.len() != j.len() || sort(x) != sort(y) {
                            continue;
                        }
                        match same_indexes(i, j) {
                            Some(same) if same.is_empty() => facts.push(format!("(= {x} {y})")),
                            Some(same) => facts.push(format!("(=> {} (= {x} {y}))", all_of(same))),
                            None => {}
                        }
                    }
                }
            }
        }
        facts
    }

    /// Make the range of `ty` a fact about `name`, when `ty` says that it is one.
    fn add_range(&mut self, name: &str, ty: Option<(ElementType, bool)>) {
        if let Some((ty, true)) = ty {
            if self.ranges.get(name) != Some(&ty) {
                let key = name.to_string();
                let old = self.ranges.insert(key.clone(), ty);
                self.range_undo.push((key, old));
            }
        }
    }

    /// `exact`, an integer `+`, `-` or `*`, with the result the machine gives. A `usize` operation
    /// stops the program on overflow, so then it has no value. It becomes a name with no facts.
    /// Each other integer type wraps.
    fn machine_result(&mut self, exact: String, ty: Option<ElementType>) -> Result<String, String> {
        if ty != Some(ElementType::USize) {
            return wrap(exact, ty);
        }
        let (lo, hi) = int_range(&ElementType::USize).expect("the range of usize");
        let undefined = self.undefined_value("overflow", &exact)?;
        Ok(format!("(ite (<= {lo} {exact} {hi}) {exact} {undefined})"))
    }

    /// `lhs / rhs` or `lhs % rhs` of integers of type `ty`. Both round toward zero, as in Rust and
    /// C. A division by 0, or of the minimum value by -1, stops the program. Then the result has
    /// no value, and it becomes a name with no facts.
    fn division(
        &mut self,
        op: &BinaryOp,
        lhs: &str,
        rhs: &str,
        ty: Option<ElementType>,
    ) -> Result<String, String> {
        let (kind, what) = match op {
            BinaryOp::Div => ("quotient", "a quotient"),
            _ => ("remainder", "a remainder"),
        };
        let ty = ty
            .filter(|t| t.int_bits().is_some() && *t != ElementType::Bool)
            .ok_or(format!("{what} whose integer type is not known"))?;
        // Leave undefined operations unconstrained instead of assuming they cannot occur.
        let undefined = self.undefined_value(kind, &format!("{lhs} {rhs} {ty:?}"))?;
        // A division by a constant stays linear, so that z3 can use its fast logic.
        let divisor = match smt_constant_magnitude(rhs) {
            Some("0") => return Ok(undefined),
            Some(digits) => digits.to_string(),
            None => {
                self.nonlinear = true;
                format!("(ite (< {rhs} 0) (- {rhs}) {rhs})")
            }
        };
        let lhs_magnitude = format!("(ite (< {lhs} 0) (- {lhs}) {lhs})");
        let value = match (op, ty.is_signed_int()) {
            (BinaryOp::Div, true) => {
                let magnitude = format!("(div {lhs_magnitude} {divisor})");
                // The quotient is below 0 when exactly one operand is.
                let negative = match smt_constant_magnitude(rhs) {
                    Some(_) if rhs.starts_with('(') => format!("(>= {lhs} 0)"),
                    Some(_) => format!("(< {lhs} 0)"),
                    None => format!("(distinct (< {lhs} 0) (< {rhs} 0))"),
                };
                format!("(ite {negative} (- {magnitude}) {magnitude})")
            }
            (BinaryOp::Div, false) => format!("(div {lhs} {rhs})"),
            (_, true) => {
                let magnitude = format!("(mod {lhs_magnitude} {divisor})");
                format!("(ite (< {lhs} 0) (- {magnitude}) {magnitude})")
            }
            (_, false) => format!("(mod {lhs} {rhs})"),
        };
        let invalid = if ty.is_signed_int() {
            let (min, _) = int_range(&ty).expect("the range of an integer type");
            format!("(or (= {rhs} 0) (and (= {lhs} {min}) (= {rhs} (- 1))))")
        } else {
            format!("(= {rhs} 0)")
        };
        Ok(format!("(ite {invalid} {undefined} {value})"))
    }

    /// `lhs << rhs` or `lhs >> rhs` of integers of type `ty`, for a constant `rhs`. `>>` is
    /// arithmetic on a signed type and logical on an unsigned one, so it rounds down, as SMT `div`
    /// by a positive number does. The program takes the count modulo the width of the type. This
    /// function does not model that: a negative count, or a count of the width or more, gives an
    /// unknown value.
    fn shift(
        &mut self,
        op: &BinaryOp,
        lhs: &str,
        rhs: &str,
        ty: Option<ElementType>,
    ) -> Result<String, String> {
        let ty = ty
            .filter(|t| t.int_bits().is_some() && *t != ElementType::Bool)
            .ok_or("a shift whose integer type is not known")?;
        let Some(digits) = smt_constant_magnitude(rhs) else {
            return Err("a shift by a value that is not a constant".to_string());
        };
        let bits = ty.int_bits().expect("the width of an integer type");
        let count = digits.parse::<u32>().ok().filter(|_| !rhs.starts_with('('));
        let Some(count) = count.filter(|c| *c < bits) else {
            return self.undefined_value("shift", &format!("{lhs} {rhs} {ty:?}"));
        };
        let factor = pow2(count);
        match op {
            BinaryOp::Shl => self.machine_result(format!("(* {lhs} {factor})"), Some(ty)),
            _ => Ok(format!("(div {lhs} {factor})")),
        }
    }

    /// `lhs & rhs` of integers of type `ty`, when one side is a constant that keeps the low `k`
    /// bits: `2^k - 1`, or `-1` for each bit. Then the result is the other side modulo `2^k`. SMT
    /// `mod` gives the value of two's complement for a negative number too.
    fn low_bits(&self, lhs: &str, rhs: &str, ty: Option<ElementType>) -> Result<String, String> {
        let ty = ty
            .filter(|t| t.int_bits().is_some() && *t != ElementType::Bool)
            .ok_or("a `&` whose integer type is not known")?;
        let (value, kept) = match (low_bit_mask(rhs), low_bit_mask(lhs)) {
            (Some(k), _) => (lhs, k),
            (None, Some(k)) => (rhs, k),
            (None, None) => {
                return Err(
                    "a `&` with no constant of the form 2^k - 1, which keeps the low bits"
                        .to_string(),
                )
            }
        };
        match kept {
            Some(k) if k < ty.int_bits().expect("the width of an integer type") => {
                Ok(format!("(mod {value} {})", pow2(k)))
            }
            _ => Ok(value.to_string()),
        }
    }

    /// The name of the unknown value of the operation `text` of the kind `kind`: `overflow`,
    /// `cast`, `quotient`, `remainder` or `shift`. One operation on the same operands has one name, so
    /// that it has one value in a query: the fact `a + b < n` proves the goal `a + b < n`.
    fn undefined_value(&mut self, kind: &str, text: &str) -> Result<String, String> {
        // The name is short. A name that held the text of the operation made the text three
        // times as long at each step of a chain such as `a + b + c`.
        let count = self.undefined_names.len();
        let name = match self.undefined_names.entry(format!("{kind} {text}")) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.get().clone(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                self.added_undefined_names.push(entry.key().clone());
                entry.insert(format!("{kind}.undefined.{count}")).clone()
            }
        };
        self.name(&name, Some(Sort::Int))
    }

    /// `expected` supplies context for literal arithmetic. Remainder requires its own operand type.
    /// `want` is the sort that the place of `expr` needs, when the place tells it.
    fn lower_expr(
        &mut self,
        expr: &Expr,
        type_of: IntTypeOf,
        expected: Option<ElementType>,
        want: Option<Sort>,
    ) -> Result<String, String> {
        match expr {
            Expr::Number(n) => {
                // A float number has no integer value. A comparison with one may not know its
                // operand type, as in a condition the prover is asked to prove.
                // A negative constant, such as the value of `const MISSING : i32 = -1`, has a sign.
                let digits = n.value.strip_prefix('-');
                if n.ty.as_ref().is_some_and(|t| t.is_float())
                    || (!is_decimal_digits(digits.unwrap_or(&n.value))
                        && n.value.parse::<f64>().is_ok())
                {
                    return Err("a float number".to_string());
                }
                expect(want, Sort::Int)?;
                // SMT-LIB writes a negative number as `(- 1)`.
                Ok(match digits {
                    Some(d) => format!("(- {d})"),
                    None => n.value.to_string(),
                })
            }
            Expr::Identifier(id) if is_bool_literal(&id.name) => {
                expect(want, Sort::Bool)?;
                Ok(id.name.to_string())
            }
            Expr::Identifier(id) => {
                let ty = type_of(expr);
                if ty.is_some() {
                    expect(want, Sort::Int)?;
                }
                let name = self.name(&solver_name(id), want)?;
                self.add_range(&name, ty);
                if !id.name.starts_with('$') && &*id.name != "_" {
                    self.record_program_name(name.clone());
                }
                Ok(name)
            }
            Expr::BinaryOp(b) => {
                let ty = if is_division(&b.op) {
                    // A comparison's result type cannot determine the signedness of a division.
                    int_type(expr, type_of)
                } else {
                    b.operand_ty
                        .clone()
                        .or_else(|| arithmetic_context_type(expr, type_of))
                        .or(expected)
                };
                expect(want, Sort::Int)?;
                let lhs = self.lower_expr(&b.lhs, type_of, ty.clone(), Some(Sort::Int))?;
                let rhs = self.lower_expr(&b.rhs, type_of, ty.clone(), Some(Sort::Int))?;
                if is_division(&b.op) {
                    return self.division(&b.op, &lhs, &rhs, ty);
                }
                match b.op {
                    BinaryOp::Shl | BinaryOp::Shr => return self.shift(&b.op, &lhs, &rhs, ty),
                    BinaryOp::BitAnd => return self.low_bits(&lhs, &rhs, ty),
                    _ => {}
                }
                let op = match b.op {
                    BinaryOp::Add => "+",
                    BinaryOp::Sub => "-",
                    BinaryOp::Mul => "*",
                    _ => return Err(format!("the `{:?}` operator", b.op)),
                };
                // An operation on two constants is a constant when the type holds the result, so
                // that the element `a[3 + 1]` has the name of `a[4]`.
                if let (Some(a), Some(c), Some(t)) = (smt_integer(&lhs), smt_integer(&rhs), &ty) {
                    let exact = match b.op {
                        BinaryOp::Add => a.checked_add(c),
                        BinaryOp::Sub => a.checked_sub(c),
                        _ => a.checked_mul(c),
                    };
                    if let Some(exact) = exact.filter(|e| type_holds(t, *e)) {
                        return Ok(smt_number(exact));
                    }
                }
                if b.op == BinaryOp::Mul
                    && smt_constant_magnitude(&lhs).is_none()
                    && smt_constant_magnitude(&rhs).is_none()
                {
                    self.nonlinear = true;
                }
                self.machine_result(format!("({} {} {})", op, lhs, rhs), ty)
            }
            Expr::RelationalOp(r) => {
                let side = r
                    .operand_ty
                    .clone()
                    .or_else(|| arithmetic_context_type(&r.lhs, type_of))
                    .or_else(|| arithmetic_context_type(&r.rhs, type_of));
                // The facts are of integers. A float name would become an integer, and the facts
                // of an integer are wrong for a float: `!(x > y)` does not give `x <= y` for NaN.
                if side.as_ref().is_some_and(|t| t.is_float()) {
                    return Err("a comparison of floats".to_string());
                }
                expect(want, Sort::Bool)?;
                let equality = matches!(r.op, RelationalOp::Eq | RelationalOp::NotEq);
                // The sides of `==` have one sort, which either side can tell. An order needs numbers.
                let sort = if equality {
                    static_sort(&r.lhs, type_of).or_else(|| static_sort(&r.rhs, type_of))
                } else {
                    Some(Sort::Int)
                };
                let lhs = self.lower_expr(&r.lhs, type_of, side.clone(), sort)?;
                let rhs = self.lower_expr(&r.rhs, type_of, side, sort)?;
                if sort.is_none() && is_name(&r.lhs) && is_name(&r.rhs) {
                    self.same_sort.push((lhs.clone(), rhs.clone()));
                }
                let op = match r.op {
                    RelationalOp::Eq => "=",
                    RelationalOp::NotEq => "distinct",
                    RelationalOp::Lt => "<",
                    RelationalOp::Le => "<=",
                    RelationalOp::Gt => ">",
                    RelationalOp::Ge => ">=",
                };
                Ok(format!("({} {} {})", op, lhs, rhs))
            }
            Expr::LogicalOp(l) => {
                expect(want, Sort::Bool)?;
                let lhs = self.lower_expr(&l.lhs, type_of, None, Some(Sort::Bool))?;
                let rhs = self.lower_expr(&l.rhs, type_of, None, Some(Sort::Bool))?;
                let op = match l.op {
                    LogicalOp::And => "and",
                    LogicalOp::Or => "or",
                };
                Ok(format!("({} {} {})", op, lhs, rhs))
            }
            Expr::UnaryOp(u) => {
                let inner_expected = (u.op == UnaryOp::Neg).then_some(expected.clone()).flatten();
                let sort = if u.op == UnaryOp::Not {
                    Sort::Bool
                } else {
                    Sort::Int
                };
                expect(want, sort)?;
                let inner = self.lower_expr(&u.expr, type_of, inner_expected, Some(sort))?;
                match u.op {
                    UnaryOp::Not => Ok(format!("(not {})", inner)),
                    // A negative literal such as `-1000` is a constant, not an operation.
                    UnaryOp::Neg
                        if matches!(*u.expr, Expr::Number(_))
                            && int_type(&u.expr, type_of).is_none_or(|ty| ty.is_signed_int()) =>
                    {
                        Ok(format!("(- {inner})"))
                    }
                    UnaryOp::Neg => {
                        let exact = format!("(- {inner})");
                        match int_type(&u.expr, type_of).or(expected) {
                            // A program cannot negate a usize. The pointer checker does, for
                            // the offset of `sub(p, n)`, and it means the exact value.
                            Some(ElementType::USize) => Ok(exact),
                            ty => wrap(exact, ty),
                        }
                    }
                    UnaryOp::Try => Err("the `?` operator".to_string()),
                }
            }
            // A field or an element is a name of its own, `|p.x|` or `|a[0]|`. The `|` quotes it
            // in SMT, so it cannot be the name of a variable: `p_x` was both.
            Expr::MemberAccess(m) => {
                let base = self.lower_expr(&m.base, type_of, None, None)?;
                let ty = type_of(expr);
                let want = want.or(ty.as_ref().map(|_| Sort::Int));
                let name = self.name(&format!("{}.{}", base.replace('|', ""), m.member), want)?;
                self.add_range(&name, ty);
                if self.program_names.contains(&base) {
                    self.record_program_name(name.clone());
                }
                Ok(name)
            }
            Expr::IndexAccess(_) => {
                // `a[i][j]` is the element `(i, j)` of `a`, so the row `a[i]` gets no name.
                let mut indexes = Vec::new();
                let mut base = expr;
                while let Expr::IndexAccess(i) = base {
                    indexes.push(&*i.index);
                    base = &i.base;
                }
                let base = self.lower_expr(base, type_of, None, None)?;
                let index = indexes
                    .into_iter()
                    .rev()
                    .map(|i| {
                        let smt = self.lower_expr(i, type_of, None, Some(Sort::Int))?;
                        if let Some(form) = crate::hir::check::range_quantifiers::linear_form(i) {
                            if let std::collections::hash_map::Entry::Vacant(entry) =
                                self.index_forms.entry(smt.clone())
                            {
                                self.added_index_forms.push(smt.clone());
                                entry.insert(form);
                            }
                        }
                        Ok(smt)
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                // For now, treat array indexing as a flattened variable (e.g. a_0).
                // Full theory of arrays would require (select a 0).
                let ty = type_of(expr);
                let want = want.or(ty.as_ref().map(|_| Sort::Int));
                let place: String =
                    index.iter().map(|i| format!("[{}]", i.replace('|', ""))).collect();
                let name = self.name(&format!("{}{place}", base.replace('|', "")), want)?;
                self.add_range(&name, ty);
                if self.program_names.contains(&base)
                    && index
                        .iter()
                        .all(|i| self.program_names.contains(i) || is_decimal_digits(i))
                {
                    self.record_program_name(name.clone());
                }
                // The elements of one base have one sort, as `equal_index_facts` compares them.
                let elements = self.elements.entry(base.clone()).or_default();
                if let Some(other) = elements.values().next().filter(|o| **o != name) {
                    self.same_sort.push((name.clone(), other.clone()));
                }
                let old = elements.insert(index.clone(), name.clone());
                if old.as_ref() != Some(&name) {
                    self.element_undo.push((base, index, old));
                }
                Ok(name)
            }
            Expr::Topology(t) => {
                let name = match &t.top {
                    Topology::CPU => "Topology_Host".to_string(),
                    Topology::NPU(e) => {
                        if let Expr::Number(n) = &**e {
                            format!("Topology_NPU_{}", n.value)
                        } else {
                            "Topology_NPU".to_string()
                        }
                    }
                    Topology::AccCore(e) => {
                        if let Expr::Number(n) = &**e {
                            format!("Topology_AccCore_{}", n.value)
                        } else {
                            "Topology_AccCore".to_string()
                        }
                    }
                    Topology::AMX => "Topology_AMX".to_string(),
                    Topology::ANE => "Topology_ANE".to_string(),
                    Topology::GPU(e) => {
                        if let Expr::Number(n) = &**e {
                            format!("Topology_GPU_{}", n.value)
                        } else {
                            "Topology_GPU".to_string()
                        }
                    }
                    // `[` cannot be in a name, so `Dev[1]` is not the name of another topology.
                    Topology::Custom(name, index) => {
                        match index.as_deref().map(crate::arch::const_topology_index) {
                            None | Some(Some(0)) => format!("Topology_{name}"),
                            Some(Some(i)) => format!("Topology_{name}[{i}]"),
                            Some(None) => format!("Topology_{name}[?]"),
                        }
                    }
                    _ => "Topology_Complex".to_string(),
                };
                expect(want, Sort::Int)?;
                self.name(&name, Some(Sort::Int))
            }
            Expr::EnumVariant(e) => {
                expect(want, Sort::Int)?;
                self.name(&format!("{}_{}", e.ty(), e.variant_name), Some(Sort::Int))
            }
            Expr::AsCast(c) => {
                let (from, to) = cast_int_types(c, type_of)
                    .ok_or("a cast whose integer source or destination type is not known")?;
                expect(want, Sort::Int)?;
                let value =
                    self.lower_expr(&c.expr, type_of, Some(from.clone()), Some(Sort::Int))?;
                // The value of a call is `$call_N as T`, and it is a value of the return type `T`.
                if matches!(&*c.expr, Expr::Identifier(id) if id.name.starts_with("$call_")) {
                    self.add_range(&value, Some((from.clone(), true)));
                }
                // A constant that `to` holds keeps its value: `3i64 as usize` is 3.
                if smt_integer(&value).is_some_and(|v| type_holds(&to, v)) {
                    return Ok(value);
                }
                if keeps_every_value(&from, &to) {
                    Ok(value)
                } else if to == ElementType::USize {
                    // A cast to usize stops the program on a value out of range, so that cast has
                    // no value. Like a remainder by zero, it becomes a name with no facts.
                    let (lo, hi) = int_range(&to).expect("the range of usize");
                    let undefined = self.undefined_value("cast", &value)?;
                    Ok(format!("(ite (<= {lo} {value} {hi}) {value} {undefined})"))
                } else {
                    wrap(value, Some(to))
                }
            }
            Expr::FunctionCall(c) if c.name.starts_with(FUNCTION_PREFIX) => {
                expect(want, Sort::Int)?;
                let mut args = Vec::new();
                for a in &c.args {
                    let ty = type_of(a).map(|(t, _)| t);
                    args.push(self.lower_expr(a, type_of, ty, Some(Sort::Int))?);
                }
                let f = format!("|{}|", c.name.replace('|', ""));
                // A function with no parameters is a name.
                if args.is_empty() {
                    return Ok(f);
                }
                Ok(format!("({f} {})", args.join(" ")))
            }
            Expr::FunctionCall(c)
                if matches!(
                    c.name.as_ref(),
                    "$all" | "$any" | crate::hir::check::range_quantifiers::WRITTEN_OUT
                ) =>
            {
                Err(
                    "`range(a, b).all(..)` or `.any(..)` under `||` or `!`, which the prover reads \
                     only as a whole fact or goal, or under `&&`"
                        .to_string(),
                )
            }
            Expr::MethodCall(m) if matches!(m.method_name.as_ref(), "all" | "any") => Err(format!(
                "`.{}(..)`, which the prover reads only as `range(a, b).{}(..)` with constant \
                 `a` and `b`, and at most {} numbers in all",
                m.method_name,
                m.method_name,
                crate::hir::check::range_quantifiers::MAX_RANGE_FACTS
            )),
            _ => Err(format!("a `{}` expression", kind_name(expr))),
        }
    }
}

/// The function and its number of parameters, when `fact` is `$call_N == f(..)` for a function `f`
/// of the solver.
fn application_fact(fact: &Expr) -> Option<(String, usize)> {
    let Expr::RelationalOp(r) = fact else {
        return None;
    };
    let Expr::AsCast(c) = &*r.rhs else {
        return None;
    };
    match &*c.expr {
        Expr::FunctionCall(f)
            if r.op == RelationalOp::Eq && f.name.starts_with(FUNCTION_PREFIX) =>
        {
            Some((format!("|{}|", f.name.replace('|', "")), f.args.len()))
        }
        _ => None,
    }
}

/// The prefixes of the names that vxc makes from a counter, such as `$end_3` for the end of a
/// `for` range, or `cast.undefined.7` for the value of a cast that does not fit. One question that a
/// function asks in two places can have other numbers in each.
const NUMBERED_NAMES: &[&str] = &[
    "$end_",
    "$exit_",
    "$body_",
    "$call_",
    "$old_",
    "$entry_",
    "$witness_",
    "$gone_",
    "discarded.",
    "overflow.undefined.",
    "quotient.undefined.",
    "remainder.undefined.",
    "shift.undefined.",
    "cast.undefined.",
    "bits.undefined.",
];

/// The prefix of `name`, a symbol such as `|$end_3|`, when it is a prefix of `NUMBERED_NAMES`
/// followed by a number.
fn numbered_prefix(name: &str) -> Option<&'static str> {
    let inner = name.strip_prefix('|')?.strip_suffix('|')?;
    NUMBERED_NAMES.iter().copied().find(|p| {
        inner
            .strip_prefix(p)
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    })
}

/// `(= x y)` for each two indexes of `i` and `j` with different texts: `i` and `j` read one
/// element when these hold. `None` when two of them are different constants, which are never equal.
fn same_indexes(i: &[String], j: &[String]) -> Option<Vec<String>> {
    let mut same = Vec::new();
    for (x, y) in i.iter().zip(j).filter(|(x, y)| x != y) {
        if smt_constant_magnitude(x).is_some() && smt_constant_magnitude(y).is_some() {
            return None;
        }
        same.push(format!("(= {x} {y})"));
    }
    Some(same)
}

/// `(x, y)` for the SMT term `(= x y)` of two symbols.
fn equality_of_two_names(term: &str) -> Option<(&str, &str)> {
    let sides = term.strip_prefix("(= ")?.strip_suffix(')')?;
    match quoted_symbols(sides)[..] {
        [x, y] if sides.len() == x.len() + 1 + y.len() => Some((x, y)),
        _ => None,
    }
}

/// The SMT conjunction of `terms`, which has at least one term.
fn all_of(mut terms: Vec<String>) -> String {
    assert!(!terms.is_empty(), "a conjunction of no terms");
    match terms.len() {
        1 => terms.remove(0),
        _ => format!("(and {})", terms.join(" ")),
    }
}

/// The symbols `|...|` of an SMT-LIB term, with their bars, in order.
fn quoted_symbols(text: &str) -> Vec<&str> {
    let mut symbols = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find('|') {
        let Some(len) = rest[start + 1..].find('|') else {
            break;
        };
        symbols.push(&rest[start..start + len + 2]);
        rest = &rest[start + len + 2..];
    }
    symbols
}

/// New names for the numbered names of a query. The names of each prefix count from 0, in the order
/// in which the assertions first use them, and then in the order of the declarations. So one
/// question has one text, and one key in the cache of the solver, wherever a function asks it.
fn renumbering(
    declarations: &std::collections::BTreeSet<String>,
    assertions: &[String],
) -> std::collections::HashMap<String, String> {
    let mut names = std::collections::HashMap::new();
    let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let used = assertions.iter().flat_map(|a| quoted_symbols(a));
    for name in used.chain(declarations.iter().map(String::as_str)) {
        if names.contains_key(name) {
            continue;
        }
        if let Some(prefix) = numbered_prefix(name) {
            let count = counts.entry(prefix).or_insert(0);
            names.insert(name.to_string(), format!("|{prefix}{count}|"));
            *count += 1;
        }
    }
    names
}

/// `text` with each symbol of `names` replaced by its new name.
fn rename(text: &str, names: &std::collections::HashMap<String, String>) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('|') {
        let Some(len) = rest[start + 1..].find('|') else {
            break;
        };
        let symbol = &rest[start..start + len + 2];
        out.push_str(&rest[..start]);
        out.push_str(names.get(symbol).map_or(symbol, String::as_str));
        rest = &rest[start + len + 2..];
    }
    out.push_str(rest);
    out
}

/// The name of `id` in a query: `x@3` for the local 3, so that two locals of one name are two
/// names. A name that is not a local keeps its text.
pub(crate) fn solver_name(id: &IdentifierExpr) -> String {
    let name = id.name.replace('.', "_");
    match id.local {
        Some(local) => format!("{name}@{}", local.0),
        None => name,
    }
}

/// `name` as the program writes it: `p.x` for `p@3.x`.
fn program_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut rest = name;
    while let Some(at) = rest.find('@') {
        out.push_str(&rest[..at]);
        rest = rest[at + 1..].trim_start_matches(|c: char| c.is_ascii_digit());
    }
    out.push_str(rest);
    out
}

fn is_bool_literal(name: &str) -> bool {
    name == "true" || name == "false"
}

/// Whether the prover lowers `e` to a name of its own.
fn is_name(e: &Expr) -> bool {
    match e {
        Expr::Identifier(id) => !is_bool_literal(&id.name),
        Expr::MemberAccess(_) | Expr::IndexAccess(_) => true,
        _ => false,
    }
}

/// The sort of `e` that its form or its integer type tells, before any fact about a name.
fn static_sort(e: &Expr, type_of: IntTypeOf) -> Option<Sort> {
    match e {
        Expr::Identifier(id) if is_bool_literal(&id.name) => Some(Sort::Bool),
        Expr::Identifier(_) | Expr::MemberAccess(_) | Expr::IndexAccess(_) => {
            type_of(e).map(|_| Sort::Int)
        }
        Expr::RelationalOp(_) | Expr::LogicalOp(_) => Some(Sort::Bool),
        Expr::UnaryOp(u) if u.op == UnaryOp::Not => Some(Sort::Bool),
        Expr::Number(_)
        | Expr::BinaryOp(_)
        | Expr::UnaryOp(_)
        | Expr::AsCast(_)
        | Expr::EnumVariant(_)
        | Expr::Topology(_) => Some(Sort::Int),
        _ => None,
    }
}

/// z3 answers `script`: whether its assertions have a solution. An error before z3 answers is
/// the outer error, and an answer that is neither `sat` nor `unsat` is the inner one.
type Asked = Result<(String, Result<bool, String>), ProveError>;

/// Sends `script` to a new z3 process. Returns `script` and the answer of z3.
fn prove_with_z3(script: &str) -> Asked {
    let (output, success) = run_z3(script)?;
    let answer = solver_result(&output, success);
    Ok((script.to_string(), answer))
}

/// The values that z3 finds for the names of `body`, the query that it answered `sat` as
/// `z3_script`, in the form of a reply to `get-value`. `None` when vxc cannot read the query, or
/// the values do not pass its check: it can read a term in another way than z3, as a remainder
/// by 0.
fn z3_values(z3_script: &str, logic: &str, body: &str) -> Result<Option<String>, ProveError> {
    let Ok(query) = crate::hir::smt_check::Query::parse(&format!("{}{body}", vx_preamble(logic)))
    else {
        return Ok(None);
    };
    let names = query.value_terms();
    if names.is_empty() {
        return Ok(None);
    }
    let (output, _) = run_z3(&format!("{z3_script}(get-value ({}))\n", names.join(" ")))?;
    let Some(get_value) = output.strip_prefix("sat\n") else {
        return Ok(None);
    };
    Ok(query
        .check_values(get_value)
        .is_ok()
        .then(|| get_value.to_string()))
}

/// Sends `script` to a new z3 process. Returns what z3 wrote, and whether it ended without an
/// error.
fn run_z3(script: &str) -> Result<(String, bool), ProveError> {
    let mut child = match Command::new("z3")
        .arg("-in")
        .arg("-smt2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Used to return Ok(false) -- UNSAT -- so the proof "trivially succeeded" and
            // compilation continued. That made a missing solver indistinguishable from a
            // discharged obligation. These prover callers do not read VX_ALLOW_UNVERIFIED,
            // so the message must not advertise that escape hatch.
            return Err(ProveError::NoSolver(
                crate::hir::solver::prover_missing_message(&e.to_string()),
            ));
        }
        Err(e) => return Err(ProveError::NoSolver(format!("Failed to spawn z3: {}", e))),
    };

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(script.as_bytes())
            .map_err(|e| ProveError::NoAnswer(e.to_string()))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| ProveError::NoAnswer(e.to_string()))?;
    let result_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
    // Each name has its sort and each term is well formed, so z3 rejects nothing. A rejected
    // fact would be left out without a word.
    assert!(
        !result_str.contains("(error"),
        "z3 rejected part of a query of the prover. This is a bug in the compiler.\n\
         The query:\n{script}\nThe answer of z3:\n{result_str}"
    );
    Ok((result_str, output.status.success()))
}

/// The most work the solver written in Vx may do on one query of the logic `logic`. A step is a
/// conflict or a propagation of the SAT solver, a pivot, a branch or a cut of simplex, or a
/// lemma of a product. It counts steps, not seconds, so the answer is the same on every machine.
/// In a run of the test suite, each linear query (QF_LIA) needed at most 923 steps, and each
/// nonlinear one (QF_NIA) that the solver answered at most 9834. A bit-vector query (QF_BV) counts
/// each propagation on the bits of each value. A shift of a 32-bit value by a variable needed more
/// than 100,000 steps, and took 0.12 s with 1,000,000.
fn vx_step_limit(logic: &str) -> u64 {
    match logic {
        "QF_NIA" | "QF_UFNIA" => 20_000,
        "QF_BV" => 1_000_000,
        _ => 10_000,
    }
}

/// The commands before the assertions of a query to the solver written in Vx, with the logic
/// `logic`.
fn vx_preamble(logic: &str) -> String {
    format!(
        "(set-option :produce-proofs true)\n(set-option :rlimit {})\n(set-logic {logic})\n",
        vx_step_limit(logic)
    )
}

/// Sends the declarations and assertions of `body` to a new session of the solver written in
/// Vx, and checks its answer (`vx_solver::Session::check`). Returns the query, the answer after
/// the check or why the check did not pass, and the steps of the search.
fn ask_vx(
    logic: &str,
    body: &str,
) -> Result<(String, Result<crate::hir::vx_solver::Answer, String>, u64), ProveError> {
    use crate::hir::vx_solver::Session;
    let mut session = Session::open()
        .map_err(|e| ProveError::NoSolver(crate::hir::solver::prover_vx_missing_message(&e)))?;
    let preamble = vx_preamble(logic);
    let reply = session.run(&preamble);
    if !reply.is_empty() {
        return Err(ProveError::NoAnswer(format!(
            "the solver written in Vx did not take the preamble: {reply}"
        )));
    }
    let script = format!("{preamble}{body}(check-sat)\n");
    let answer = session.check(&preamble, body);
    Ok((script, answer, session.steps()))
}

/// The query that a solver answered, its answer, and the steps of the solver written in Vx: `None`
/// for z3. The answer is `None` for `unsat`, and for `sat` the reply to `get-value`: empty for z3.
type AskedWithSteps = Result<(String, Result<Option<String>, String>, Option<u64>), ProveError>;

/// `ask_vx`, with an answer of `unknown` as an error.
fn prove_with_vx(logic: &str, body: &str) -> AskedWithSteps {
    use crate::hir::vx_solver::Answer;
    let (script, answer, steps) = ask_vx(logic, body)?;
    let answer = match answer {
        Ok(Answer::Sat(values)) => Ok(Some(values)),
        Ok(Answer::Unsat) => Ok(None),
        Ok(Answer::Unknown) => Err(format!(
            "the solver written in Vx found neither a proof nor a counterexample. It may have \
             reached its limit of {} steps",
            vx_step_limit(logic)
        )),
        Err(e) => Err(e),
    };
    Ok((script, answer, Some(steps)))
}

/// With `VX_SOLVER_QUERIES=<folder>`, `prove` writes each query to `<folder>/<hash>.smt2`, with
/// the answer of the solver. It also adds a line to `<folder>/calls.txt` for each call: the hash,
/// the answer and the microseconds that the solver took, and for the solver written in Vx its
/// steps. A query that a worker answered before takes 0 steps. With `VX_SOLVER=both`, the line has
/// the answer of z3 and its microseconds, and then the answer, the microseconds and the steps of
/// the solver written in Vx. The answer of the solver written in Vx is `rejected` when it did not
/// pass the check of vxc.
fn save_query(
    folder: &std::path::Path,
    script: &str,
    status: &str,
    time: std::time::Duration,
    steps: Option<u64>,
    vx_call: Option<(&str, std::time::Duration, u64)>,
) {
    let fail = |e: std::io::Error| -> ! {
        panic!(
            "{QUERIES_FOLDER}: cannot write to {}: {e}",
            folder.display()
        )
    };
    std::fs::create_dir_all(folder).unwrap_or_else(|e| fail(e));
    let hash = format!("{:016x}", fnv1a(script.as_bytes()));
    // Two workers can write the same query. Each writes a file of its own and renames it, so no
    // worker reads or writes a part of the file of another worker.
    let thread = format!("{:?}", std::thread::current().id());
    let thread: String = thread.chars().filter(char::is_ascii_digit).collect();
    let part = folder.join(format!(".{hash}.{}.{thread}", std::process::id()));
    std::fs::write(&part, format!("(set-info :status {status})\n{script}"))
        .unwrap_or_else(|e| fail(e));
    std::fs::rename(&part, folder.join(format!("{hash}.smt2"))).unwrap_or_else(|e| fail(e));
    // One write of one short line to a file opened to append: lines of two workers do not mix.
    let steps = steps.map(|n| format!(" {n}")).unwrap_or_default();
    let vx = match vx_call {
        Some((vx_status, vx_time, vx_steps)) => {
            format!(" {vx_status} {} {vx_steps}", vx_time.as_micros())
        }
        None => String::new(),
    };
    let line = format!("{hash} {status} {}{steps}{vx}\n", time.as_micros());
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(folder.join("calls.txt"))
        .and_then(|mut f| f.write_all(line.as_bytes()))
        .unwrap_or_else(|e| fail(e));
}

/// The answer of z3 is its last line.
fn solver_result(result: &str, successful_exit: bool) -> Result<bool, String> {
    match result.lines().next_back().unwrap_or("").trim() {
        "unsat" => Ok(false),
        "sat" => Ok(true),
        _ if !successful_exit => Err(format!("z3 failed: {result}")),
        "unknown" => Err(format!(
            "z3 found neither a proof nor a counterexample. It may have reached its limit of \
             {Z3_STEP_LIMIT} steps"
        )),
        _ => Err(format!("Unexpected z3 output: {result}")),
    }
}

/// The value of `smt` when it is an integer constant, `5` or `(- 5)`.
fn smt_integer(smt: &str) -> Option<i128> {
    match smt.strip_prefix("(- ").and_then(|s| s.strip_suffix(')')) {
        Some(digits) if is_decimal_digits(digits) => digits.parse::<i128>().ok()?.checked_neg(),
        _ if is_decimal_digits(smt) => smt.parse().ok(),
        _ => None,
    }
}

/// `value` as an SMT term.
fn smt_number(value: i128) -> String {
    match value < 0 {
        true => format!("(- {})", value.unsigned_abs()),
        false => value.to_string(),
    }
}

/// Whether the integer type `ty` holds `value`. A `usize` holds 0 to `i64::MAX`.
fn type_holds(ty: &ElementType, value: i128) -> bool {
    let Some(bits) = ty.int_bits().filter(|_| *ty != ElementType::Bool) else {
        return false;
    };
    match ty {
        ElementType::USize => (0..=i128::from(i64::MAX)).contains(&value),
        t if t.is_signed_int() => {
            bits >= 128 || (-(1i128 << (bits - 1))..1i128 << (bits - 1)).contains(&value)
        }
        _ => value >= 0 && (bits >= 127 || value < 1i128 << bits),
    }
}

/// The digits of `smt` when it is an integer constant, `5` or `(- 5)`, and `None` otherwise.
fn smt_constant_magnitude(smt: &str) -> Option<&str> {
    let digits = smt
        .strip_prefix("(- ")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(smt);
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(digits)
}

/// When `smt` is a constant that keeps the low bits of the other side of a `&`, how many bits it
/// keeps: `Some(k)` for `2^k - 1`, and `None` for `-1`, which keeps each bit.
fn low_bit_mask(smt: &str) -> Option<Option<u32>> {
    if smt == "(- 1)" {
        return Some(None);
    }
    if !is_decimal_digits(smt) {
        return None;
    }
    let next = num_bigint::BigUint::parse_bytes(smt.as_bytes(), 10)? + 1u32;
    let k = next.trailing_zeros().expect("a number above 0");
    (next.count_ones() == 1).then_some(Some(k as u32))
}

/// The SMT text of `e` when it is an integer literal, as `lower_expr` writes it: `5` or `(- 5)`.
fn integer_literal(e: &Expr) -> Option<String> {
    match e {
        Expr::Number(n) => match n.value.strip_prefix('-') {
            Some(d) if is_decimal_digits(d) => Some(format!("(- {d})")),
            None if is_decimal_digits(&n.value) => Some(n.value.to_string()),
            _ => None,
        },
        Expr::UnaryOp(u) if u.op == UnaryOp::Neg => match &*u.expr {
            Expr::Number(n) if is_decimal_digits(&n.value) => Some(format!("(- {})", n.value)),
            _ => None,
        },
        _ => None,
    }
}

/// Recover an expression's own type without borrowing a comparison's operand type.
pub(crate) fn int_type(e: &Expr, type_of: IntTypeOf) -> Option<ElementType> {
    if let Some((ty, _)) = type_of(e) {
        return Some(ty);
    }
    match e {
        Expr::Number(n) => n.ty.clone(),
        Expr::BinaryOp(b) => {
            if let Some(ty) = &b.operand_ty {
                return Some(ty.clone());
            }
            let lhs = int_type(&b.lhs, type_of);
            let rhs = int_type(&b.rhs, type_of);
            if (lhs.is_none() && !untyped_literal_expression(&b.lhs))
                || (rhs.is_none() && !untyped_literal_expression(&b.rhs))
            {
                return None;
            }
            match (lhs, rhs) {
                (Some(a), Some(b)) if a != b => None,
                (None, None) => None,
                (a, b) => a.or(b),
            }
        }
        Expr::UnaryOp(u) => int_type(&u.expr, type_of),
        Expr::AsCast(c) => integer_scalar(&c.target_ty),
        _ => None,
    }
}

fn untyped_integer_literal(e: &Expr) -> bool {
    match e {
        Expr::Number(n) => n.ty.is_none() && is_decimal_digits(&n.value),
        Expr::UnaryOp(u) if u.op == UnaryOp::Neg => untyped_integer_literal(&u.expr),
        _ => false,
    }
}

fn untyped_literal_expression(e: &Expr) -> bool {
    match e {
        Expr::BinaryOp(b) if b.operand_ty.is_none() => {
            untyped_literal_expression(&b.lhs) && untyped_literal_expression(&b.rhs)
        }
        Expr::UnaryOp(u) if u.op == UnaryOp::Neg => untyped_literal_expression(&u.expr),
        _ => untyped_integer_literal(e),
    }
}

fn literal_default_type(e: &Expr) -> Option<ElementType> {
    match e {
        Expr::Number(n) if n.ty.is_none() && untyped_integer_literal(e) => {
            Some(crate::parser::expr::default_number_elem(&n.value))
        }
        Expr::UnaryOp(u) if u.op == UnaryOp::Neg => literal_default_type(&u.expr),
        Expr::BinaryOp(b) if b.operand_ty.is_none() => {
            let lhs = literal_default_type(&b.lhs)?;
            (literal_default_type(&b.rhs)? == lhs).then_some(lhs)
        }
        _ => None,
    }
}

pub(crate) fn cast_source_type(e: &Expr, type_of: IntTypeOf) -> Option<ElementType> {
    int_type(e, type_of).or_else(|| literal_default_type(e))
}

/// Apply surrounding types before defaulting literal expressions or replacing callee names.
pub(crate) fn with_integer_types(e: &Expr, type_of: IntTypeOf) -> Expr {
    with_integer_context(e, None, type_of)
}

pub(crate) fn with_integer_context(
    e: &Expr,
    expected: Option<ElementType>,
    type_of: IntTypeOf,
) -> Expr {
    // Each node is built from its typed children. A clone of the node before the children are
    // typed would copy the whole tree under it at each level, and take quadratic time on a long
    // `||`.
    fn typed(e: &Expr, expected: Option<ElementType>, type_of: IntTypeOf) -> Expr {
        let child = |c: &Expr, ty| Box::new(typed(c, ty, type_of));
        match e {
            Expr::Number(n) if n.ty.is_none() && untyped_integer_literal(e) => {
                let mut n = n.clone();
                n.ty = expected.or_else(|| literal_default_type(e));
                Expr::Number(n)
            }
            Expr::BinaryOp(b) => {
                let own = int_type(e, type_of);
                let ty = own.or_else(|| {
                    untyped_literal_expression(e)
                        .then(|| expected.clone().or_else(|| literal_default_type(e)))
                        .flatten()
                });
                let child_context = ty
                    .clone()
                    .or_else(|| (!is_division(&b.op)).then_some(expected).flatten());
                Expr::BinaryOp(BinaryOpExpr {
                    lhs: child(&b.lhs, child_context.clone()),
                    op: b.op.clone(),
                    rhs: child(&b.rhs, child_context),
                    span: b.span,
                    operand_ty: ty,
                })
            }
            Expr::RelationalOp(r) => {
                let ty = r
                    .operand_ty
                    .clone()
                    .or_else(|| int_type(&r.lhs, type_of))
                    .or_else(|| int_type(&r.rhs, type_of))
                    .or_else(|| literal_default_type(&r.lhs))
                    .or_else(|| literal_default_type(&r.rhs));
                Expr::RelationalOp(RelationalOpExpr {
                    lhs: child(&r.lhs, ty.clone()),
                    op: r.op.clone(),
                    rhs: child(&r.rhs, ty),
                    span: r.span,
                    operand_ty: r.operand_ty.clone(),
                })
            }
            Expr::LogicalOp(l) => Expr::LogicalOp(LogicalOpExpr {
                lhs: child(&l.lhs, None),
                op: l.op.clone(),
                rhs: child(&l.rhs, None),
                span: l.span,
            }),
            Expr::UnaryOp(u) => Expr::UnaryOp(UnaryOpExpr {
                op: u.op.clone(),
                expr: child(&u.expr, if u.op == UnaryOp::Neg { expected } else { None }),
                span: u.span,
            }),
            Expr::AsCast(c) => {
                // A cast's destination is not the context of its source expression.
                let expr = child(&c.expr, None);
                let source_ty = c
                    .source_ty
                    .clone()
                    .or_else(|| int_type(&expr, type_of).map(Type::Scalar));
                Expr::AsCast(AsCastExpr {
                    expr,
                    target_ty: c.target_ty.clone(),
                    source_ty,
                    span: c.span,
                })
            }
            // Calls receive argument context from their declared parameters during abstraction.
            _ => e.clone(),
        }
    }
    typed(e, expected, type_of)
}

/// Whether `op` is `/` or `%`. The signedness of each depends on its own operand type, and each
/// has no value for a divisor of 0.
fn is_division(op: &BinaryOp) -> bool {
    matches!(op, BinaryOp::Div | BinaryOp::Rem)
}

/// Preserve context for older arithmetic facts whose local variables left scope.
fn arithmetic_context_type(e: &Expr, type_of: IntTypeOf) -> Option<ElementType> {
    match e {
        Expr::BinaryOp(b) if !is_division(&b.op) => b
            .operand_ty
            .clone()
            .or_else(|| arithmetic_context_type(&b.lhs, type_of))
            .or_else(|| arithmetic_context_type(&b.rhs, type_of)),
        Expr::UnaryOp(u) => arithmetic_context_type(&u.expr, type_of),
        _ => int_type(e, type_of),
    }
}

fn integer_scalar(ty: &Type) -> Option<ElementType> {
    match ty {
        Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool => Some(e.clone()),
        _ => None,
    }
}

fn cast_int_types(c: &AsCastExpr, type_of: IntTypeOf) -> Option<(ElementType, ElementType)> {
    let from = match &c.source_ty {
        Some(ty) => integer_scalar(ty)?,
        None => cast_source_type(&c.expr, type_of)?,
    };
    Some((from, integer_scalar(&c.target_ty)?))
}

/// Whether each source value fits in the destination. A usize holds 0 to i64::MAX.
fn keeps_every_value(from: &ElementType, to: &ElementType) -> bool {
    let width = |e: &ElementType| match e {
        ElementType::USize => (63, false),
        e => (e.int_bits().unwrap_or(0), e.is_signed_int()),
    };
    let ((from_bits, from_signed), (to_bits, to_signed)) = (width(from), width(to));
    match (from_signed, to_signed) {
        (true, false) => false,
        (false, true) => to_bits > from_bits,
        _ => to_bits >= from_bits,
    }
}

fn can_model_integer_cast(c: &AsCastExpr) -> bool {
    integer_scalar(&c.target_ty).is_some()
        && c.source_ty
            .as_ref()
            .is_none_or(|ty| integer_scalar(ty).is_some())
}

/// `e` without the `&` or `&mut` before a place. At a call, the field `self.n` of a `&c`
/// argument is the field `c.n`.
pub fn without_borrow(e: &Expr) -> &Expr {
    match e {
        Expr::Borrow(b) => without_borrow(&b.expr),
        _ => e,
    }
}

/// `2^bits`, in decimal.
fn pow2(bits: u32) -> String {
    assert!(bits <= 256, "no integer type is wider than 256 bits");
    (num_bigint::BigUint::from(1u32) << bits).to_string()
}

/// Whether `text` is a whole number with no sign, such as `42`: the text of an integer literal.
fn is_decimal_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

/// The smallest and largest value of an integer type, as numbers. `None` for a type that is not an
/// integer, and for one wider than `i128` holds.
fn int_bounds(ty: &ElementType) -> Option<(i128, i128)> {
    let bits = ty.int_bits().filter(|_| *ty != ElementType::Bool)?;
    Some(match ty {
        ElementType::USize => (0, (1i128 << 63) - 1),
        t if t.is_signed_int() && bits <= 127 => {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        }
        _ if bits <= 126 => (0, (1i128 << bits) - 1),
        _ => return None,
    })
}

/// The smallest and largest value of an integer type, as SMT terms. `usize` holds 0 to
/// `i64::MAX`. `None` for a type that is not an integer.
fn int_range(ty: &ElementType) -> Option<(String, String)> {
    let bits = ty.int_bits().filter(|_| *ty != ElementType::Bool)?;
    let max = |b: u32| {
        let p = pow2(b);
        format!("(- {p} 1)")
    };
    Some(match ty {
        ElementType::USize => ("0".to_string(), max(63)),
        t if t.is_signed_int() => (format!("(- {})", pow2(bits - 1)), max(bits - 1)),
        _ => ("0".to_string(), max(bits)),
    })
}

/// `exact`, an integer `+`, `-`, `*` or negation, wrapped at the width of the type, as the machine
/// does for each integer type but `usize`. A float stays as it is. `None` means the type is not
/// known, and the prover cannot model the operation.
fn wrap(exact: String, ty: Option<ElementType>) -> Result<String, String> {
    let Some(ty) = ty else {
        return Err("an operation whose integer type is not known".to_string());
    };
    assert!(
        ty != ElementType::USize,
        "a usize operation does not wrap: it stops the program on overflow"
    );
    if ty.is_float() {
        return Ok(exact);
    }
    let Some(bits) = ty.int_bits().filter(|_| ty != ElementType::Bool) else {
        return Err(format!("an operation on `{ty:?}`"));
    };
    let m = pow2(bits);
    if ty.is_signed_int() {
        let h = pow2(bits - 1);
        Ok(format!("(- (mod (+ {exact} {h}) {m}) {h})"))
    } else {
        Ok(format!("(mod {exact} {m})"))
    }
}

/// Whether the prover can model `e`: names, numbers, `+`, `-`, `*`, `/`, `%`, a shift by a literal,
/// a `&` with a literal `2^k - 1` or `-1`, comparisons, `&&`, `||`, `!`, negation, field and
/// element reads of those, integer casts, and calls with such arguments, or references to them,
/// whose results are known through the callee's `ensures`.
pub fn is_modelled(e: &Expr) -> bool {
    match e {
        Expr::Number(_) | Expr::Identifier(_) => true,
        Expr::FunctionCall(c) => c.args.iter().all(|a| is_modelled(without_borrow(a))),
        Expr::AsCast(c) => can_model_integer_cast(c) && is_modelled(&c.expr),
        Expr::BinaryOp(b) => {
            let mask = |e: &Expr| integer_literal(e).is_some_and(|c| low_bit_mask(&c).is_some());
            let modelled = match b.op {
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem => {
                    true
                }
                BinaryOp::Shl | BinaryOp::Shr => integer_literal(&b.rhs).is_some(),
                BinaryOp::BitAnd => mask(&b.lhs) || mask(&b.rhs),
                _ => false,
            };
            modelled && is_modelled(&b.lhs) && is_modelled(&b.rhs)
        }
        Expr::RelationalOp(r) => is_modelled(&r.lhs) && is_modelled(&r.rhs),
        Expr::LogicalOp(l) => is_modelled(&l.lhs) && is_modelled(&l.rhs),
        Expr::UnaryOp(u) => is_modelled(&u.expr),
        Expr::MemberAccess(m) => is_modelled(&m.base),
        Expr::IndexAccess(i) => is_modelled(&i.base) && is_modelled(&i.index),
        _ => false,
    }
}

/// `e` with each name in `names` replaced by its expression: a callee's `requires` with the call's
/// arguments in place of the parameters. The kinds of expression `is_modelled` accepts are
/// walked, and so are method calls such as `v.len()` and reads such as `*r`. The checker reads
/// `*r` as the place behind `r`, so an `r` of the callee must not stay. Anything else is left as
/// it is.
pub fn substitute_names(
    e: &Expr,
    names: &std::collections::HashMap<crate::symbol::Symbol, Expr>,
) -> Expr {
    substitute_by(e, &|id| names.get(&id.name).cloned())
}

/// A variable that a fact names: a name, and the local that it is. A `Var` with no local is
/// each variable of its name, as a parameter in the contract of a callee is.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Var {
    pub name: crate::symbol::Symbol,
    pub local: Option<LocalId>,
}

impl Var {
    pub(crate) fn of(id: &IdentifierExpr) -> Var {
        Var {
            name: id.name.clone(),
            local: id.local,
        }
    }

    /// Whether `other`, a variable that a fact names, is this variable.
    pub(crate) fn is(&self, other: &Var) -> bool {
        other.name == self.name && (self.local.is_none() || other.local == self.local)
    }

    pub(crate) fn names(&self, id: &IdentifierExpr) -> bool {
        id.name == self.name && (self.local.is_none() || id.local == self.local)
    }

    /// A use of this variable, with its local, as `Var::of` reads it.
    pub(crate) fn as_use(&self) -> IdentifierExpr {
        IdentifierExpr {
            local: self.local,
            name: self.name.clone(),
            span: crate::syntax::Span::default(),
        }
    }
}

/// `e` with the expression of each variable of `vars` in place of the variable.
pub(crate) fn substitute_vars(e: &Expr, vars: &[(Var, Expr)]) -> Expr {
    substitute_by(e, &|id| {
        (vars.iter())
            .find(|(v, _)| v.names(id))
            .map(|(_, with)| with.clone())
    })
}

/// `e` with `with(id)` in place of each name `id` for which it gives an expression.
fn substitute_by(e: &Expr, with: &dyn Fn(&IdentifierExpr) -> Option<Expr>) -> Expr {
    let sub = |x: &Expr| Box::new(substitute_by(x, with));
    // Each expression is built from its new parts. A clone of the expression first would copy
    // its whole subtree at every level.
    match e {
        Expr::Identifier(id) => with(id).unwrap_or_else(|| e.clone()),
        Expr::BinaryOp(b) => Expr::BinaryOp(BinaryOpExpr {
            lhs: sub(&b.lhs),
            op: b.op.clone(),
            rhs: sub(&b.rhs),
            span: b.span,
            operand_ty: b.operand_ty.clone(),
        }),
        Expr::RelationalOp(r) => Expr::RelationalOp(RelationalOpExpr {
            lhs: sub(&r.lhs),
            op: r.op.clone(),
            rhs: sub(&r.rhs),
            span: r.span,
            operand_ty: r.operand_ty.clone(),
        }),
        Expr::LogicalOp(l) => Expr::LogicalOp(LogicalOpExpr {
            lhs: sub(&l.lhs),
            op: l.op.clone(),
            rhs: sub(&l.rhs),
            span: l.span,
        }),
        Expr::UnaryOp(u) => Expr::UnaryOp(UnaryOpExpr {
            op: u.op.clone(),
            expr: sub(&u.expr),
            span: u.span,
        }),
        Expr::MemberAccess(m) => Expr::MemberAccess(MemberAccessExpr {
            base: sub(&m.base),
            member: m.member.clone(),
            struct_ty: m.struct_ty.clone(),
            span: m.span,
        }),
        Expr::IndexAccess(i) => Expr::IndexAccess(IndexAccessExpr {
            base: sub(&i.base),
            index: sub(&i.index),
            span: i.span,
        }),
        Expr::AsCast(c) => Expr::AsCast(AsCastExpr {
            expr: sub(&c.expr),
            target_ty: c.target_ty.clone(),
            source_ty: c.source_ty.clone(),
            span: c.span,
        }),
        Expr::FunctionCall(c) => Expr::FunctionCall(FunctionCallExpr {
            owner_type_args: c.owner_type_args.clone(),
            name: c.name.clone(),
            local: c.local,
            type_args: c.type_args.clone(),
            args: c.args.iter().map(|a| *sub(a)).collect(),
            span: c.span,
            by_the_compiler: c.by_the_compiler,
        }),
        Expr::Borrow(b) => Expr::Borrow(BorrowExpr {
            expr: sub(&b.expr),
            is_mut: b.is_mut,
            span: b.span,
        }),
        Expr::MethodCall(m) => Expr::MethodCall(MethodCallExpr {
            base: sub(&m.base),
            method_name: m.method_name.clone(),
            type_args: m.type_args.clone(),
            args: m.args.iter().map(|a| *sub(a)).collect(),
            span: m.span,
        }),
        Expr::Dereference(d) => Expr::Dereference(DereferenceExpr {
            expr: sub(&d.expr),
            ty: d.ty.clone(),
            span: d.span,
        }),
        _ => e.clone(),
    }
}

/// `e` without its place in the source, with the type of each literal, operator and cast. Two
/// expressions with one key have one value. `None` for a kind of expression this does not write.
pub(crate) fn value_key(e: &Expr) -> Option<String> {
    Some(match e {
        Expr::Number(n) => format!("{}:{:?}", n.value, n.ty),
        Expr::Identifier(id) => solver_name(id),
        Expr::BinaryOp(b) => format!(
            "({:?} {:?} {} {})",
            b.op,
            b.operand_ty,
            value_key(&b.lhs)?,
            value_key(&b.rhs)?
        ),
        Expr::RelationalOp(r) => format!(
            "({:?} {:?} {} {})",
            r.op,
            r.operand_ty,
            value_key(&r.lhs)?,
            value_key(&r.rhs)?
        ),
        Expr::LogicalOp(l) => format!("({:?} {} {})", l.op, value_key(&l.lhs)?, value_key(&l.rhs)?),
        Expr::UnaryOp(u) => format!("({:?} {})", u.op, value_key(&u.expr)?),
        Expr::AsCast(c) => format!(
            "(as {:?} {:?} {})",
            c.target_ty,
            c.source_ty,
            value_key(&c.expr)?
        ),
        _ => return None,
    })
}

/// `e` as Vx source, for the kinds of expression `is_modelled` accepts, or `None` for any other.
pub fn to_source(e: &Expr) -> Option<String> {
    Some(match e {
        Expr::Number(n) => n.value.to_string(),
        Expr::Identifier(id) => id.name.to_string(),
        Expr::BinaryOp(b) => {
            let op = match b.op {
                BinaryOp::Add => "+",
                BinaryOp::Sub => "-",
                BinaryOp::Mul => "*",
                BinaryOp::Div => "/",
                BinaryOp::Rem => "%",
                _ => return None,
            };
            // The operators group from the left, so a right operand at the same level keeps
            // its parentheses: `a - (b - c)`.
            let level = binding_level(e);
            format!(
                "{} {op} {}",
                operand_source(&b.lhs, level)?,
                operand_source(&b.rhs, level + 1)?
            )
        }
        Expr::RelationalOp(r) => {
            let op = match r.op {
                RelationalOp::Eq => "==",
                RelationalOp::NotEq => "!=",
                RelationalOp::Lt => "<",
                RelationalOp::Le => "<=",
                RelationalOp::Gt => ">",
                RelationalOp::Ge => ">=",
            };
            format!(
                "{} {op} {}",
                operand_source(&r.lhs, COMPARISON + 1)?,
                operand_source(&r.rhs, COMPARISON + 1)?
            )
        }
        Expr::LogicalOp(l) => {
            let op = match l.op {
                LogicalOp::And => "&&",
                LogicalOp::Or => "||",
            };
            format!("({}) {op} ({})", to_source(&l.lhs)?, to_source(&l.rhs)?)
        }
        Expr::UnaryOp(u) => match u.op {
            UnaryOp::Not => format!("!({})", to_source(&u.expr)?),
            UnaryOp::Neg => {
                let text = operand_source(&u.expr, UNARY)?;
                // `--x` is not an expression, so the negation of `-x` or `-1` is `-(-x)`.
                if text.starts_with('-') {
                    format!("-({text})")
                } else {
                    format!("-{text}")
                }
            }
            UnaryOp::Try => format!("{}?", operand_source(&u.expr, POSTFIX)?),
        },
        Expr::MemberAccess(m) => format!("{}.{}", operand_source(&m.base, POSTFIX)?, m.member),
        Expr::IndexAccess(i) => format!(
            "{}[{}]",
            operand_source(&i.base, POSTFIX)?,
            to_source(&i.index)?
        ),
        Expr::AsCast(c) => format!("{} as {}", operand_source(&c.expr, UNARY)?, c.target_ty),
        Expr::FunctionCall(_) => {
            let q = crate::hir::check::range_quantifiers::quantifier(e)?;
            let method = if q.all { "all" } else { "any" };
            format!(
                "range({}, {}).{method}(..)",
                to_source(q.at)?,
                to_source(q.end)?
            )
        }
        _ => return None,
    })
}

// How tightly each kind of expression binds, from loosest to tightest, in the order of the
// parser.
const LOGICAL: u8 = 1;
const COMPARISON: u8 = 2;
const SUM: u8 = 3;
const PRODUCT: u8 = 4;
const CAST: u8 = 5;
const UNARY: u8 = 6;
const POSTFIX: u8 = 7;

fn binding_level(e: &Expr) -> u8 {
    match e {
        Expr::LogicalOp(_) => LOGICAL,
        Expr::RelationalOp(_) => COMPARISON,
        Expr::BinaryOp(b) => match b.op {
            BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem => PRODUCT,
            _ => SUM,
        },
        Expr::AsCast(_) => CAST,
        Expr::UnaryOp(u) if u.op != UnaryOp::Try => UNARY,
        _ => POSTFIX,
    }
}

/// `e` as the operand of an operator that binds at `level`. It is in parentheses when it binds
/// less tightly, so the quote means what the program wrote: `(a + b) * c`, `-(x as i64)`.
fn operand_source(e: &Expr, level: u8) -> Option<String> {
    let text = to_source(e)?;
    Some(if binding_level(e) < level {
        format!("({text})")
    } else {
        text
    })
}

/// The kind of expression `e` is, as its name in the syntax tree: `Grad`, `IndirectCall`.
fn kind_name(e: &Expr) -> String {
    let debug = format!("{e:?}");
    debug
        .split(['(', ' ', '{'])
        .next()
        .unwrap_or("an")
        .to_string()
}

/// `!e`.
pub fn negate(e: &Expr) -> Expr {
    Expr::UnaryOp(UnaryOpExpr {
        op: UnaryOp::Not,
        expr: Box::new(e.clone()),
        span: Span::default(),
    })
}

/// A fact that is never true, `0 == 1`: what is known where control cannot reach.
pub fn unreachable_fact() -> Expr {
    let number = |v: &str| {
        Box::new(Expr::Number(NumberExpr::new(
            v.to_string(),
            None,
            Span::default(),
        )))
    };
    Expr::RelationalOp(RelationalOpExpr {
        lhs: number("0"),
        op: RelationalOp::Eq,
        rhs: number("1"),
        span: Span::default(),
        operand_ty: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Times each query in the folder `VX_BENCH_QUERIES` as `prove` asks it: z3 in a new process,
    /// and the solver written in Vx in a new session, with the check of vxc and with no cache.
    /// Prints one `csv,` line for each query and solver: the file, the logic, the solver, the
    /// microseconds and the answer. `VX_BENCH_ORDER` gives the order of the two solvers.
    #[test]
    #[ignore = "timing of z3 and the solver written in Vx; benchmarks/smt_solver/prover_queries.py runs it"]
    fn bench_queries_against_z3() {
        use crate::hir::vx_solver::{Answer, Session};
        let folder = std::env::var("VX_BENCH_QUERIES").expect("set VX_BENCH_QUERIES to a folder");
        let order = std::env::var("VX_BENCH_ORDER").unwrap_or("z3,vx".into());
        let mut files: Vec<_> = std::fs::read_dir(&folder)
            .expect("cannot read the folder of VX_BENCH_QUERIES")
            .map(|e| {
                e.expect("cannot read the folder of VX_BENCH_QUERIES")
                    .path()
            })
            .filter(|p| p.extension().is_some_and(|x| x == "smt2"))
            .collect();
        files.sort();
        assert!(!files.is_empty(), "{folder} has no .smt2 file");
        for path in &files {
            let text = std::fs::read_to_string(path).expect("cannot read a query");
            // A query of `VX_SOLVER_QUERIES` has its options and its logic, then its body.
            let (_, rest) = text
                .split_once("(set-logic ")
                .expect("a query has a set-logic");
            let (logic, rest) = rest.split_once(")\n").expect("a query has a set-logic");
            let body = rest
                .split("(check-sat)")
                .next()
                .expect("a query has a body");
            let name = path
                .file_stem()
                .expect("a file has a name")
                .to_string_lossy();
            for which in order.split(',') {
                let start = std::time::Instant::now();
                let answer = if which == "z3" {
                    let script = format!(
                        "(set-option :rlimit {Z3_STEP_LIMIT})\n(set-logic {logic})\n{body}(check-sat)\n"
                    );
                    match prove_with_z3(&script).expect("z3 did not answer").1 {
                        Ok(true) => "sat",
                        Ok(false) => "unsat",
                        Err(_) => "unknown",
                    }
                } else {
                    let mut session = Session::open().expect("build the library first");
                    let preamble = vx_preamble(logic);
                    assert!(
                        session.run(&preamble).is_empty(),
                        "{name}: the preamble failed"
                    );
                    match session.check_uncached(&preamble, body) {
                        Ok(Answer::Sat(_)) => "sat",
                        Ok(Answer::Unsat) => "unsat",
                        Ok(Answer::Unknown) => "unknown",
                        Err(_) => "rejected",
                    }
                };
                let us = start.elapsed().as_secs_f64() * 1e6;
                println!("csv,{name},{logic},{which},{us:.1},{answer}");
            }
        }
    }

    #[test]
    fn literal_defaults_do_not_type_unknown_variables() {
        let literal = Expr::Number(NumberExpr::new("255".into(), None, Span::default()));
        assert_eq!(
            cast_source_type(&literal, &|_| None),
            Some(ElementType::I32)
        );
        let unknown = Expr::Identifier(IdentifierExpr::new("unknown".into(), Span::default()));
        assert_eq!(cast_source_type(&unknown, &|_| None), None);
    }

    #[test]
    fn a_quotient_and_a_remainder_need_their_own_operand_type() {
        let unknown = Expr::Identifier(IdentifierExpr::new("unknown".into(), Span::default()));
        for (op, error) in [
            (BinaryOp::Rem, "a remainder whose integer type is not known"),
            (BinaryOp::Div, "a quotient whose integer type is not known"),
        ] {
            for divisor_type in [None, Some(ElementType::U32)] {
                let division = Expr::BinaryOp(BinaryOpExpr::new(
                    Box::new(unknown.clone()),
                    op.clone(),
                    Box::new(Expr::Number(NumberExpr::new(
                        "10".into(),
                        divisor_type.clone(),
                        Span::default(),
                    ))),
                    Span::default(),
                ));
                let mut prover = SmtProver::new();
                let division = with_integer_context(&division, Some(ElementType::U32), &|_| None);
                assert_eq!(
                    prover.lower_expr(&division, &|_| None, Some(ElementType::U32), None),
                    Err(error.to_string()),
                    "{op:?} of an unknown operand, with the divisor type {divisor_type:?}"
                );
            }
        }
    }

    /// The fact `lhs op rhs == 0` on i64 values.
    fn i64_fact(lhs: &str, op: BinaryOp, rhs: &str) -> Expr {
        let operand = |text: &str| match text.parse::<i64>() {
            Ok(_) => Expr::Number(NumberExpr::new(
                text.into(),
                Some(ElementType::I64),
                Span::default(),
            )),
            Err(_) => Expr::Identifier(IdentifierExpr::new(text.into(), Span::default())),
        };
        Expr::RelationalOp(RelationalOpExpr::new(
            Box::new(Expr::BinaryOp(BinaryOpExpr::new(
                Box::new(operand(lhs)),
                op,
                Box::new(operand(rhs)),
                Span::default(),
            ))),
            RelationalOp::Eq,
            Box::new(operand("0")),
            Span::default(),
        ))
    }

    /// Each name of a test is an i64 whose range is a fact.
    fn i64_names(e: &Expr) -> Option<(ElementType, bool)> {
        match e {
            Expr::Identifier(_) => Some((ElementType::I64, true)),
            _ => None,
        }
    }

    /// Lowers the fact `lhs op rhs == 0` on i64 values to its integer form.
    fn add_i64_fact(
        prover: &mut SmtProver,
        lhs: &str,
        op: BinaryOp,
        rhs: &str,
    ) -> Result<(), String> {
        let fact = i64_fact(lhs, op, rhs);
        prover
            .lower_expr(&fact, &i64_names, None, Some(Sort::Bool))
            .map(|_| ())
    }

    /// A fact with no integer form, but with a bit-vector form, is kept for a bit-vector query.
    #[test]
    fn a_fact_with_only_a_bit_vector_form_is_kept() {
        let mut prover = SmtProver::new();
        let fact = i64_fact("x", BinaryOp::BitXor, "y");
        assert_eq!(prover.add_constraint(&fact, &i64_names), Ok(()));
        assert!(
            prover.bit_facts,
            "the fact did not mark the facts for a bit-vector query"
        );
        assert!(prover.assertions.is_empty(), "the fact got an integer form");
        // `/` has no bit-vector form, and `^` has no integer form.
        let both = Expr::LogicalOp(LogicalOpExpr::new(
            Box::new(i64_fact("x", BinaryOp::Div, "y")),
            LogicalOp::And,
            Box::new(i64_fact("x", BinaryOp::BitXor, "y")),
            Span::default(),
        ));
        let mut prover = SmtProver::new();
        assert!(prover.add_constraint(&both, &i64_names).is_err());
    }

    /// Everything that a prover holds, in a form that two provers can compare.
    fn prover_state(p: &SmtProver) -> String {
        use std::collections::BTreeMap;
        fn sorted<V: std::fmt::Debug>(
            m: &std::collections::HashMap<String, V>,
        ) -> BTreeMap<String, String> {
            m.iter()
                .map(|(k, v)| (k.clone(), format!("{v:?}")))
                .collect()
        }
        let counts: BTreeMap<&String, &usize> = p.assertion_counts.iter().collect();
        format!(
            "{:?}\n{:?}\n{}\n{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}\n{:?}",
            p.script_body(false),
            p.script_body(true),
            p.bits.body(),
            p.assertions,
            p.declarations,
            sorted(&p.ranges),
            sorted(&p.sorts),
            p.same_sort,
            sorted(&p.undefined_names),
            p.elements,
            p.program_names,
            p.functions,
            sorted(&p.index_forms),
            counts,
            (p.nonlinear, p.bit_goal, p.bit_facts, p.goal_has_bits),
        )
    }

    fn element(base: &str, index: &str) -> Expr {
        let index = Expr::Number(NumberExpr::new(
            index.into(),
            Some(ElementType::I64),
            Span::default(),
        ));
        Expr::IndexAccess(IndexAccessExpr::new(
            Box::new(name_expr(base)),
            Box::new(index),
            Span::default(),
        ))
    }

    fn zero() -> Expr {
        Expr::Number(NumberExpr::new(
            "0".into(),
            Some(ElementType::I64),
            Span::default(),
        ))
    }

    /// A rollback undoes each kind of change: a second copy of a fact, a new name, a `_`, a new
    /// range of a name, a new sort, a pair of names of one sort, an unknown value, a new element of
    /// an old base and of a new base, a fact or a goal with only a bit-vector form, and a product
    /// of two names.
    #[test]
    fn a_rollback_gives_back_the_prover_of_its_checkpoint() {
        let i32_names = |e: &Expr| match e {
            Expr::Identifier(_) | Expr::MemberAccess(_) | Expr::IndexAccess(_) => {
                Some((ElementType::I32, true))
            }
            _ => None,
        };
        let app_fact = |call: &str, f: &str, arg: &str| {
            let rhs = Expr::AsCast(AsCastExpr {
                expr: Box::new(Expr::FunctionCall(FunctionCallExpr::by_the_compiler(
                    format!("{FUNCTION_PREFIX}{f}").into(),
                    vec![name_expr(arg)],
                    Span::default(),
                ))),
                target_ty: Type::Scalar(ElementType::I64),
                source_ty: Some(Type::Scalar(ElementType::I64)),
                span: Span::default(),
            });
            equal(name_expr(call), rhs)
        };
        let mut prover = SmtProver::new();
        for fact in [
            i64_fact("x", BinaryOp::Add, "y"),
            equal(name_expr("w"), zero()),
            equal(element("a", "0"), zero()),
            app_fact("$call_0", "keep_fn", "x"),
        ] {
            prover.add_constraint(&fact, &i64_names).unwrap();
        }
        let cp = prover.checkpoint();
        let before = prover_state(&prover);
        let first = prover.assertions[0].clone();

        // The same fact again: the prover has it twice.
        prover
            .add_constraint(&i64_fact("x", BinaryOp::Add, "y"), &i64_names)
            .unwrap();
        prover.lower_term(&name_expr("_"), &i64_names).unwrap();
        // `w` is an i32 now, so its range changes.
        prover
            .add_constraint(&equal(name_expr("w"), zero()), &i32_names)
            .unwrap();
        prover
            .add_constraint(&name_expr("c"), &|_| None)
            .expect("a condition");
        prover
            .add_constraint(&equal(name_expr("d"), name_expr("e")), &|_| None)
            .unwrap();
        prover
            .add_constraint(&i64_fact("x", BinaryOp::Div, "y"), &i64_names)
            .unwrap();
        prover
            .add_constraint(&i64_fact("x", BinaryOp::Mul, "z"), &i64_names)
            .unwrap();
        for fact in [element("a", "1"), element("b", "0")] {
            prover
                .add_constraint(&equal(fact, zero()), &i32_names)
                .unwrap();
        }
        // 2D element with a linear index expression populates `elements` (2D), `index_forms`, and
        // `program_names`.
        let idx_plus_one = Expr::BinaryOp(BinaryOpExpr::new(
            Box::new(name_expr("x")),
            BinaryOp::Add,
            Box::new(Expr::Number(NumberExpr::new(
                "1".into(),
                Some(ElementType::I64),
                Span::default(),
            ))),
            Span::default(),
        ));
        let elem_2d = Expr::IndexAccess(IndexAccessExpr::new(
            Box::new(Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(name_expr("mat")),
                Box::new(name_expr("x")),
                Span::default(),
            ))),
            Box::new(idx_plus_one),
            Span::default(),
        ));
        prover
            .add_constraint(&equal(elem_2d, zero()), &i32_names)
            .unwrap();
        // Function application facts: an extra fact on an existing function, a duplicate, and a
        // brand-new function.
        prover
            .add_constraint(&app_fact("$call_1", "keep_fn", "y"), &i64_names)
            .unwrap();
        prover
            .add_constraint(&app_fact("$call_1", "keep_fn", "y"), &i64_names)
            .unwrap();
        prover
            .add_constraint(&app_fact("$call_2", "temp_fn", "z"), &i64_names)
            .unwrap();
        // A failing application fact must not leak its function entry or declarations.
        let bad_app = equal(
            name_expr("$call_3"),
            Expr::AsCast(AsCastExpr {
                expr: Box::new(Expr::FunctionCall(FunctionCallExpr::by_the_compiler(
                    format!("{FUNCTION_PREFIX}bad_fn").into(),
                    vec![Expr::Number(NumberExpr::new(
                        "1.5".into(),
                        None,
                        Span::default(),
                    ))],
                    Span::default(),
                ))),
                target_ty: Type::Scalar(ElementType::I64),
                source_ty: Some(Type::Scalar(ElementType::I64)),
                span: Span::default(),
            }),
        );
        assert!(prover.add_constraint(&bad_app, &i64_names).is_err());
        assert!(!prover.functions.contains_key("|$fn:bad_fn|"));
        let field = Expr::MemberAccess(MemberAccessExpr::new(
            Box::new(name_expr("p")),
            "x".into(),
            Span::default(),
        ));
        prover
            .add_constraint(&equal(field, zero()), &i32_names)
            .unwrap();
        assert!(prover.ranges.contains_key("|a[1]|"));
        assert!(prover.ranges.contains_key("|p.x|"));
        assert!(prover.program_names.contains("|p.x|"));
        assert!(prover.functions.contains_key("|$fn:temp_fn|"));
        assert_eq!(prover.functions["|$fn:keep_fn|"].1.len(), 2);
        prover
            .add_constraint(&i64_fact("x", BinaryOp::BitXor, "y"), &i64_names)
            .unwrap();
        prover
            .add_goal(&i64_fact("x", BinaryOp::BitOr, "y"), &i64_names)
            .unwrap();
        assert!(prover.nonlinear && prover.bit_facts && prover.bit_goal && prover.goal_has_bits);
        assert_eq!(prover.assertion_counts.get(&first), Some(&2));
        assert_ne!(prover_state(&prover), before);

        prover.rollback(cp);
        assert_eq!(prover_state(&prover), before);
        assert_eq!(prover.checkpoint(), cp);
        assert!(prover.has_fact(&first), "the fact of the checkpoint");
        assert!(
            !prover.elements.contains_key("|b|"),
            "a base with no element"
        );
        assert!(
            !prover.functions.contains_key("|$fn:temp_fn|"),
            "a function added after the checkpoint"
        );
        assert_eq!(
            prover.functions["|$fn:keep_fn|"].1.len(),
            1,
            "the checkpoint function fact stays"
        );
    }

    /// A fact whose integer form fails part of the way leaves no name of that part. A fact with
    /// a bit-vector form is still kept for a bit-vector query.
    #[test]
    fn a_fact_with_no_integer_form_leaves_no_names_in_the_integer_query() {
        let mut prover = SmtProver::new();
        prover
            .add_constraint(&i64_fact("x", BinaryOp::Add, "y"), &i64_names)
            .unwrap();
        let before = prover_state(&prover);
        // `p / q == 0` lowers, and gives `p`, `q` and an unknown value. `^` does not lower, and
        // `/` has no bit-vector form, so the fact has no form at all.
        let neither = Expr::LogicalOp(LogicalOpExpr::new(
            Box::new(i64_fact("p", BinaryOp::Div, "q")),
            LogicalOp::And,
            Box::new(i64_fact("p", BinaryOp::BitXor, "q")),
            Span::default(),
        ));
        assert!(prover.add_constraint(&neither, &i64_names).is_err());
        assert_eq!(prover_state(&prover), before, "after a fact with no form");
        assert!(prover.add_goal(&neither, &i64_names).is_err());
        assert_eq!(prover_state(&prover), before, "after a goal with no form");

        // `r + s` lowers before `^` fails. The fact has a bit-vector form.
        let sum = Expr::BinaryOp(BinaryOpExpr::new(
            Box::new(name_expr("r")),
            BinaryOp::Add,
            Box::new(name_expr("s")),
            Span::default(),
        ));
        let xor = Expr::BinaryOp(BinaryOpExpr::new(
            Box::new(sum),
            BinaryOp::BitXor,
            Box::new(name_expr("t")),
            Span::default(),
        ));
        prover
            .add_constraint(&equal(xor, zero()), &i64_names)
            .expect("a fact with a bit-vector form");
        assert!(prover.bit_facts);
        assert!(
            !prover.declarations.contains("|r|"),
            "a name of the integer form that failed"
        );
        assert!(prover.bits.body().contains("|r|"), "the bit-vector form");
    }

    /// Lower `lhs op rhs` as a fact on i64 values and say whether z3 needs nonlinear arithmetic.
    fn needs_nonlinear(lhs: &str, op: BinaryOp, rhs: &str) -> bool {
        let mut prover = SmtProver::new();
        add_i64_fact(&mut prover, lhs, op, rhs).expect("a fact the prover can model");
        prover.nonlinear
    }

    #[test]
    fn a_shift_by_a_constant_and_a_mask_of_low_bits_are_linear() {
        assert!(!needs_nonlinear("x", BinaryOp::Shl, "3"));
        assert!(!needs_nonlinear("x", BinaryOp::Shr, "3"));
        assert!(!needs_nonlinear("x", BinaryOp::BitAnd, "255"));
        assert!(!needs_nonlinear("255", BinaryOp::BitAnd, "x"));
    }

    #[test]
    fn the_prover_says_which_shift_or_mask_it_cannot_read() {
        let not_constant = "a shift by a value that is not a constant";
        let not_low_bits = "a `&` with no constant of the form 2^k - 1, which keeps the low bits";
        for (lhs, op, rhs, error) in [
            ("x", BinaryOp::Shl, "y", not_constant),
            ("x", BinaryOp::Shr, "y", not_constant),
            ("x", BinaryOp::BitAnd, "254", not_low_bits),
            ("x", BinaryOp::BitAnd, "y", not_low_bits),
            ("x", BinaryOp::BitOr, "1", "the `BitOr` operator"),
            ("x", BinaryOp::BitXor, "1", "the `BitXor` operator"),
        ] {
            let mut prover = SmtProver::new();
            assert_eq!(
                add_i64_fact(&mut prover, lhs, op.clone(), rhs),
                Err(error.to_string()),
                "{lhs} {op:?} {rhs}"
            );
        }
    }

    #[test]
    fn a_mask_keeps_the_low_bits_only_when_it_is_two_to_the_k_minus_one() {
        assert_eq!(low_bit_mask("0"), Some(Some(0)));
        assert_eq!(low_bit_mask("1"), Some(Some(1)));
        assert_eq!(low_bit_mask("255"), Some(Some(8)));
        assert_eq!(low_bit_mask("18446744073709551615"), Some(Some(64)));
        assert_eq!(low_bit_mask("(- 1)"), Some(None));
        assert_eq!(low_bit_mask("254"), None);
        assert_eq!(low_bit_mask("256"), None);
        assert_eq!(low_bit_mask("(- 2)"), None);
    }

    /// One question asked in two places has one text only when each name of an unknown value
    /// gets a new number.
    #[test]
    fn the_unknown_values_of_a_quotient_and_a_shift_get_new_numbers() {
        for prefix in ["quotient.undefined.", "shift.undefined."] {
            assert_eq!(numbered_prefix(&format!("|{prefix}7|")), Some(prefix));
        }
    }

    #[test]
    fn only_a_product_quotient_or_remainder_of_two_unknowns_is_nonlinear() {
        assert!(!needs_nonlinear("x", BinaryOp::Mul, "3"));
        assert!(!needs_nonlinear("3", BinaryOp::Mul, "x"));
        assert!(!needs_nonlinear("x", BinaryOp::Div, "10"));
        assert!(!needs_nonlinear("x", BinaryOp::Div, "-10"));
        assert!(!needs_nonlinear("x", BinaryOp::Rem, "10"));
        assert!(!needs_nonlinear("x", BinaryOp::Add, "y"));
        assert!(needs_nonlinear("x", BinaryOp::Mul, "y"));
        assert!(needs_nonlinear("x", BinaryOp::Div, "y"));
        assert!(needs_nonlinear("x", BinaryOp::Rem, "y"));
    }

    fn name_expr(name: &str) -> Expr {
        Expr::Identifier(IdentifierExpr::new(name.into(), Span::default()))
    }

    fn equal(lhs: Expr, rhs: Expr) -> Expr {
        Expr::RelationalOp(RelationalOpExpr::new(
            Box::new(lhs),
            RelationalOp::Eq,
            Box::new(rhs),
            Span::default(),
        ))
    }

    /// `d == c` comes before the fact `c`, which makes `c` a condition. `d` must be one too.
    #[test]
    fn a_name_compared_with_a_condition_is_a_condition() {
        let mut prover = SmtProver::new();
        let facts = [equal(name_expr("d"), name_expr("c")), name_expr("c")];
        for fact in &facts {
            prover
                .add_constraint(fact, &|_| None)
                .expect("a fact on names");
        }
        let sorts = prover.resolve_sorts().expect("one sort for each name");
        assert_eq!(
            sorts.get("|c|"),
            Some(&Sort::Bool),
            "a fact `c` did not make `c` a condition"
        );
        assert_eq!(
            sorts.get("|d|"),
            Some(&Sort::Bool),
            "`d == c` did not give `d` the sort of `c`"
        );
    }

    /// `name as i64`, the form of a call's name and of an application in a fact.
    fn as_i64(e: Expr) -> Expr {
        let ty = Type::Scalar(ElementType::I64);
        Expr::AsCast(AsCastExpr {
            expr: Box::new(e),
            target_ty: ty.clone(),
            source_ty: Some(ty),
            span: Span::default(),
        })
    }

    /// The fact `$call_N == f(args)`.
    fn application(call: &str, f: &str, args: &[&str]) -> Expr {
        let args = args.iter().map(|a| name_expr(a)).collect();
        let name = format!("{FUNCTION_PREFIX}{f}");
        let app = FunctionCallExpr::by_the_compiler(name.into(), args, Span::default());
        equal(as_i64(name_expr(call)), as_i64(Expr::FunctionCall(app)))
    }

    /// A query declares a function with two facts `$call_N == f(..)` or more. The fact of a function
    /// with one says nothing, so the query leaves it out. A function with no parameters is a name.
    #[test]
    fn a_query_has_the_functions_of_two_calls_or_more() {
        let mut prover = SmtProver::new();
        let i64_names = |_: &Expr| Some((ElementType::I64, false));
        for fact in [
            application("$call_0", "f", &["x", "y"]),
            application("$call_1", "f", &["y", "y"]),
            application("$call_2", "g", &["x"]),
            application("$call_3", "h", &[]),
            application("$call_4", "h", &[]),
        ] {
            prover.add_constraint(&fact, &i64_names).unwrap();
        }
        let body = prover.script_body(false).unwrap();
        assert!(
            body.contains("(declare-fun |$fn:f| (Int Int) Int)\n"),
            "{body}"
        );
        assert!(body.contains("(|$fn:f| |x| |y|)"), "{body}");
        assert!(!body.contains("$fn:g"), "{body}");
        assert!(body.contains("(declare-fun |$fn:h| () Int)\n"), "{body}");
        assert!(body.contains(" |$fn:h|)"), "{body}");
    }

    /// `let _ = a; let _ = b;` says nothing about `a == b`.
    #[test]
    fn each_underscore_is_a_name_of_its_own() {
        let mut prover = SmtProver::new();
        let i64_names = |_: &Expr| Some((ElementType::I64, false));
        let first = prover.lower_term(&name_expr("_"), &i64_names).unwrap();
        let second = prover.lower_term(&name_expr("_"), &i64_names).unwrap();
        assert_ne!(first, second, "two `_` got one name");
    }

    /// `a + b + c` on usize, written twice, has the same term both times. The names of its two
    /// unknown values are short: they do not hold the text of the operation.
    #[test]
    fn a_usize_operation_has_one_short_name_for_its_unknown_value() {
        let add = |lhs: Expr, rhs: &str| {
            let mut sum = BinaryOpExpr::new(
                Box::new(lhs),
                BinaryOp::Add,
                Box::new(name_expr(rhs)),
                Span::default(),
            );
            sum.operand_ty = Some(ElementType::USize);
            Expr::BinaryOp(sum)
        };
        let chain = add(add(name_expr("a"), "b"), "c");
        let usize_names = |e: &Expr| match e {
            Expr::Identifier(_) => Some((ElementType::USize, true)),
            _ => None,
        };
        let mut prover = SmtProver::new();
        let first = prover.lower_term(&chain, &usize_names).unwrap();
        let second = prover.lower_term(&chain, &usize_names).unwrap();
        assert_eq!(first, second, "one operation got two unknown values");
        let unknown: Vec<&String> = prover
            .declarations
            .iter()
            .filter(|name| name.contains("overflow.undefined"))
            .collect();
        assert_eq!(
            unknown,
            ["|overflow.undefined.0|", "|overflow.undefined.1|"],
            "the names of the unknown values of `a + b` and `a + b + c`"
        );
    }

    #[test]
    fn the_answer_after_a_solver_error_still_counts() {
        assert_eq!(solver_result("sat", true), Ok(true));
        assert_eq!(solver_result("unsat", true), Ok(false));
        assert!(solver_result("unknown", true).is_err());
        let error = "(error \"line 8 column 15: invalid assert command, term is not Boolean\")";
        assert_eq!(solver_result(&format!("{error}\nunsat"), false), Ok(false));
        assert_eq!(solver_result(&format!("{error}\nsat"), false), Ok(true));
        assert!(solver_result(&format!("{error}\nunknown"), false).is_err());
        assert!(solver_result(error, false).is_err());
    }

    #[test]
    fn one_question_has_one_text_whatever_the_counters_gave_its_made_up_names() {
        // The question of a function at two places, where the counters were at other numbers.
        let ask = |first: usize, second: usize, cast: usize| {
            let mut p = SmtProver::new();
            let a = p.name(&format!("$end_{first}"), Some(Sort::Int)).unwrap();
            let b = p.name(&format!("$end_{second}"), Some(Sort::Int)).unwrap();
            let c = p
                .name(&format!("cast.undefined.{cast}"), Some(Sort::Int))
                .unwrap();
            let i = p.name("i", Some(Sort::Int)).unwrap();
            p.add_smt(format!("(< {i} {a})"));
            p.add_smt(format!("(< {a} {b})"));
            p.add_smt(format!("(= {c} (+ {i} 1))"));
            p.script_body(false).unwrap()
        };
        // `$end_10` sorts before `$end_9`, and `$end_1` before `$end_2`, so the order of the
        // declarations differed too.
        let text = "(declare-const |$end_0| Int)\n(declare-const |$end_1| Int)\n\
                    (declare-const |cast.undefined.0| Int)\n(declare-const |i| Int)\n\
                    (assert (< |i| |$end_0|))\n(assert (< |$end_0| |$end_1|))\n\
                    (assert (= |cast.undefined.0| (+ |i| 1)))\n";
        assert_eq!(ask(10, 9, 41), text);
        assert_eq!(ask(2, 1, 3), text);
        assert_eq!(ask(0, 1, 0), text);
    }

    #[test]
    fn the_hash_of_a_query_is_fnv1a() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn a_query_asked_twice_makes_one_file_and_two_lines() {
        let folder = std::env::temp_dir().join(format!("vx-solver-queries-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let query = "(set-logic QF_LIA)\n(declare-const |x| Int)\n(check-sat)\n";
        let other = "(set-logic QF_LIA)\n(check-sat)\n";
        let us = std::time::Duration::from_micros;
        save_query(&folder, query, "sat", us(7), None, None);
        save_query(&folder, query, "sat", us(8), Some(120), None);
        save_query(
            &folder,
            query,
            "sat",
            us(9),
            None,
            Some(("sat", us(40), 130)),
        );
        save_query(
            &folder,
            other,
            "unsat",
            us(5),
            None,
            Some(("rejected", us(3), 0)),
        );
        let mut names: Vec<String> = std::fs::read_dir(&folder)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        let hash = format!("{:016x}", fnv1a(query.as_bytes()));
        let other_hash = format!("{:016x}", fnv1a(other.as_bytes()));
        let mut want = vec![
            "calls.txt".to_string(),
            format!("{hash}.smt2"),
            format!("{other_hash}.smt2"),
        ];
        want.sort();
        assert_eq!(names, want, "the files in the folder");
        assert_eq!(
            std::fs::read_to_string(folder.join(format!("{hash}.smt2"))).unwrap(),
            format!("(set-info :status sat)\n{query}")
        );
        assert_eq!(
            std::fs::read_to_string(folder.join("calls.txt")).unwrap(),
            format!(
                "{hash} sat 7\n{hash} sat 8 120\n{hash} sat 9 sat 40 130\n\
                 {other_hash} unsat 5 rejected 3 0\n"
            )
        );
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_query_names_a_local_with_its_id_and_a_message_without_it() {
        let mut x = IdentifierExpr::new("x".into(), Span::default());
        assert_eq!(solver_name(&x), "x");
        x.local = Some(LocalId(3));
        assert_eq!(solver_name(&x), "x@3");
        assert_eq!(program_name("p@3.x"), "p.x");
        assert_eq!(program_name("a@12[i@4]"), "a[i]");
        assert_eq!(program_name("$old_2"), "$old_2");
    }

    #[test]
    fn values_name_the_program_names_in_the_order_of_the_facts() {
        let mut prover = SmtProver::new();
        prover.add_smt("(= |r| (+ |p| |remainder.undefined.0|))".to_string());
        prover.add_smt("(not |b|)".to_string());
        prover.add_smt("(< |p| |$call_0|)".to_string());
        for name in ["|p|", "|r|", "|b|"] {
            prover.program_names.insert(name.to_string());
        }
        let get_value =
            "((|b| false) (|p| (- 3)) (|r| 4) (|remainder.undefined.0| 7) (|$call_0| 0))";
        let values = prover.program_values(get_value);
        let values: Vec<(&str, &str)> = values.iter().map(|(n, v)| (&**n, &**v)).collect();
        assert_eq!(values, [("r", "4"), ("p", "-3"), ("b", "false")]);
    }

    #[test]
    fn z3_gives_values_that_pass_the_check_of_vxc() {
        let body = "(declare-const |x| Int)\n(assert (> |x| 5))\n(assert (< |x| 7))\n";
        let script = format!("(set-logic QF_LIA)\n{body}(check-sat)\n");
        assert_eq!(
            z3_values(&script, "QF_LIA", body),
            Ok(Some("((|x| 6))".to_string()))
        );
    }

    #[test]
    fn prove_writes_its_query_with_the_answer_of_z3() {
        let folder = std::env::temp_dir().join(format!("vx-prover-query-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let mut prover = SmtProver::new();
        prover.add_smt("(< 2 1)".to_string());
        assert_eq!(prover.prove_and_save(Some(&folder), false, false), Ok(None));
        let calls = std::fs::read_to_string(folder.join("calls.txt")).unwrap();
        let hash = calls.split(' ').next().unwrap();
        let query = std::fs::read_to_string(folder.join(format!("{hash}.smt2"))).unwrap();
        assert!(
            query.starts_with("(set-info :status unsat)\n") && query.contains("(assert (< 2 1))"),
            "{query}"
        );
        assert!(calls.starts_with(&format!("{hash} unsat ")), "{calls}");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A prover with the facts `assertions` and the elements `elements`, each as its base, the
    /// SMT terms of its indexes and its name.
    fn prover_with(assertions: &[&str], elements: &[(&str, &[&str], &str)]) -> SmtProver {
        let mut prover = SmtProver::new();
        prover.assertions = assertions.iter().map(|a| a.to_string()).collect();
        for (base, index, name) in elements {
            let index = index.iter().map(|i| i.to_string()).collect();
            let base = prover.elements.entry(base.to_string()).or_default();
            base.insert(index, name.to_string());
        }
        prover
    }

    #[test]
    fn only_a_fact_that_two_names_are_equal_gives_their_elements_one_value() {
        let elements: &[(&str, &[&str], &str)] = &[
            ("|a|", &["1"], "|a[1]|"),
            ("|b|", &["|i|"], "|b[i]|"),
            ("|c|", &["1"], "|c[1]|"),
            ("|d|", &["1"], "|d[1]|"),
        ];
        // `c == b` and `b == a` put `a`, `b` and `c` in one class. The solver can find `d == a`
        // from the other fact, but that says nothing about the elements of `d`.
        let prover = prover_with(
            &["(= |c| |b|)", "(= |b| |a|)", "(= (+ |d| 0) |a|)"],
            elements,
        );
        assert_eq!(
            prover.equal_value_facts(&std::collections::HashMap::new()),
            [
                "(=> (= 1 |i|) (= |a[1]| |b[i]|))",
                "(= |a[1]| |c[1]|)",
                "(=> (= |i| 1) (= |b[i]| |c[1]|))",
            ]
        );
    }

    #[test]
    fn equal_tensors_give_one_value_to_elements_of_one_rank_and_one_sort() {
        // The row `b[1]` of a tensor with two dimensions is not the element `a[1][2]`.
        let rows: &[(&str, &[&str], &str)] =
            &[("|a|", &["1", "2"], "|a[1][2]|"), ("|b|", &["1"], "|b[1]|")];
        let prover = prover_with(&["(= |a| |b|)"], rows);
        assert_eq!(
            prover.equal_value_facts(&std::collections::HashMap::new()),
            [] as [&str; 0]
        );
        // A condition and a number cannot be equal in SMT.
        let elements: &[(&str, &[&str], &str)] =
            &[("|a|", &["0"], "|a[0]|"), ("|b|", &["0"], "|b[0]|")];
        let prover = prover_with(&["(= |a| |b|)"], elements);
        let bool_a = std::collections::HashMap::from([("|a[0]|".to_string(), Sort::Bool)]);
        assert_eq!(prover.equal_value_facts(&bool_a), [] as [&str; 0]);
        let mut both = bool_a;
        both.insert("|b[0]|".to_string(), Sort::Bool);
        assert_eq!(prover.equal_value_facts(&both), ["(= |a[0]| |b[0]|)"]);
    }
}
