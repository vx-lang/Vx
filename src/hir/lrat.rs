//===- lrat.rs - Vx Compiler ---------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A checker of LRAT proofs, which show that a formula in conjunctive normal form has no solution.
// The solver in std::algo::sat writes such a proof for each `unsat` answer. vxc checks it here, so
// a bug in the solver cannot make vxc accept a false fact. The design is in
// docs/discussions/a_solver_written_in_vx_that_replaces_z3.md, section 2.5.
//
//===----------------------------------------------------------------------===//

use rustc_hash::FxHashMap;

/// One step of an LRAT proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// The clause `clause` gets the id `id`. `hints` are the ids of the clauses that unit
    /// propagation uses, in order, to check that the clause follows from the earlier ones.
    Add {
        id: u64,
        clause: Vec<i32>,
        hints: Vec<i64>,
    },
    /// The clauses with these ids are not needed any more.
    Delete { ids: Vec<u64> },
}

/// Why a proof is not valid.
#[derive(Debug, PartialEq, Eq)]
pub enum CheckError {
    /// A step adds a clause with an id that is not above each earlier id.
    IdNotIncreasing { id: u64 },
    /// A hint of step `id` names no clause, or a clause that a step deleted.
    UnknownHint { id: u64, hint: i64 },
    /// A hint of step `id` is true, or has more than one literal with no value.
    BadHint { id: u64, hint: i64 },
    /// The hints of step `id` force no conflict.
    NotImplied { id: u64 },
    /// Step `id` has a negative hint, which is a RAT step. The checker does not support those.
    RatStep { id: u64 },
    /// No step adds the empty clause.
    NoEmptyClause,
}

/// Checks that `steps` prove that the clauses of `formula` have no solution. Clause `i` of the
/// formula, from 0, has the id `i + 1`.
pub fn check(formula: &[Vec<i32>], steps: &[Step]) -> Result<(), CheckError> {
    check_on_threads(formula, steps, 1)
}

/// Gives the same answer as `check`, with the unit propagation of the steps on `threads` threads.
///
/// The check of a step needs only its clause and the clauses that its hints name. So a first
/// pass, in order, finds the steps that add and delete each clause. Then the threads check the
/// steps by unit propagation, and the first step that fails gives the answer.
pub fn check_on_threads(
    formula: &[Vec<i32>],
    steps: &[Step],
    threads: usize,
) -> Result<(), CheckError> {
    check_in_chunks(formula, steps, threads, CHUNK)
}

/// The number of steps that a thread takes at a time.
const CHUNK: usize = 1024;

fn check_in_chunks(
    formula: &[Vec<i32>],
    steps: &[Step],
    threads: usize,
    chunk: usize,
) -> Result<(), CheckError> {
    let plan = Plan::new(formula, steps);
    match plan.first_failure(threads.max(1), chunk) {
        Some(error) => Err(error),
        None => plan.end,
    }
}

/// A step that adds a clause.
struct StepCheck<'a> {
    id: u64,
    clause: &'a [i32],
    hints: &'a [i64],
}

/// What the first pass of a check finds.
struct Plan<'a> {
    /// The clauses that a hint can name: the clauses of the formula, then the clause of each step
    /// of `checks`. So `checks[i]` adds `clauses[formula_len + i]`.
    clauses: Vec<&'a [i32]>,
    formula_len: usize,
    /// The index in `clauses` of each added clause, by its id.
    added: FxHashMap<u64, u32>,
    /// For each clause, the position in `checks` of the first step after its deletion.
    gone_from: Vec<usize>,
    /// The steps to check by unit propagation, in the order of the proof.
    checks: Vec<StepCheck<'a>>,
    /// The answer when each step of `checks` holds.
    end: Result<(), CheckError>,
}

impl<'a> Plan<'a> {
    fn new(formula: &'a [Vec<i32>], steps: &'a [Step]) -> Self {
        let mut plan = Plan {
            clauses: formula.iter().map(Vec::as_slice).collect(),
            formula_len: formula.len(),
            added: FxHashMap::default(),
            gone_from: vec![usize::MAX; formula.len()],
            checks: Vec::new(),
            end: Err(CheckError::NoEmptyClause),
        };
        let mut last_id = formula.len() as u64;
        for step in steps {
            match step {
                Step::Delete { ids } => {
                    for &id in ids {
                        if let Some(k) = plan.index_of(id) {
                            plan.gone_from[k] = plan.gone_from[k].min(plan.checks.len());
                        }
                    }
                }
                Step::Add { id, clause, hints } => {
                    if *id <= last_id {
                        plan.end = Err(CheckError::IdNotIncreasing { id: *id });
                        break;
                    }
                    last_id = *id;
                    plan.checks.push(StepCheck {
                        id: *id,
                        clause,
                        hints,
                    });
                    if clause.is_empty() {
                        plan.end = Ok(());
                        break;
                    }
                    assert!(
                        plan.clauses.len() < u32::MAX as usize,
                        "an LRAT proof has more than 2^32 - 1 clauses"
                    );
                    plan.added.insert(*id, plan.clauses.len() as u32);
                    plan.clauses.push(clause);
                    plan.gone_from.push(usize::MAX);
                }
            }
        }
        plan
    }

    /// The index in `clauses` of the clause with the id `id`, if the formula has it or a step
    /// added it.
    fn index_of(&self, id: u64) -> Option<usize> {
        if id >= 1 && id <= self.formula_len as u64 {
            return Some(id as usize - 1);
        }
        self.added.get(&id).map(|&k| k as usize)
    }

    /// The clause that `hint` names, for the step at position `at` in `checks`: a clause of the
    /// formula or of an earlier step, that no step before `at` deleted.
    fn clause_of_hint(&self, hint: i64, at: usize) -> Option<&'a [i32]> {
        let k = self.index_of(u64::try_from(hint).ok()?)?;
        (k < self.formula_len + at && at < self.gone_from[k]).then(|| self.clauses[k])
    }

    /// The error of the first step of `checks` that does not hold. The steps go in chunks of
    /// `chunk` steps, and thread `t` of `threads` threads checks chunks `t`, `t + threads`,
    /// `t + 2 * threads` and so on. Each thread stops at its first failed step, so the first of
    /// these failures is the first failed step of the proof.
    fn first_failure(&self, threads: usize, chunk: usize) -> Option<CheckError> {
        let failures: Vec<Option<(usize, CheckError)>> = if threads == 1 {
            vec![self.check_chunks(0, 1, chunk)]
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| s.spawn(move || self.check_chunks(t, threads, chunk)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a thread of the LRAT check panicked"))
                    .collect()
            })
        };
        failures
            .into_iter()
            .flatten()
            .min_by_key(|(at, _)| *at)
            .map(|(_, error)| error)
    }

    /// Checks the chunks of `chunk` steps number `first`, `first + every`, `first + 2 * every`
    /// and so on, in order. Gives the first step of them that fails, with its position in
    /// `checks`.
    fn check_chunks(
        &self,
        first: usize,
        every: usize,
        chunk: usize,
    ) -> Option<(usize, CheckError)> {
        let mut values = Values::default();
        let mut start = first * chunk;
        while start < self.checks.len() {
            for at in start..(start + chunk).min(self.checks.len()) {
                if let Err(error) = self.check_step(at, &mut values) {
                    return Some((at, error));
                }
            }
            start += every * chunk;
        }
        None
    }

    /// Checks one step by unit propagation: each literal of its clause is false, each hint but
    /// the last forces one literal, and then a hint has only false literals.
    fn check_step(&self, at: usize, values: &mut Values) -> Result<(), CheckError> {
        let result = self.propagate_hints(at, values);
        values.clear();
        result
    }

    fn propagate_hints(&self, at: usize, values: &mut Values) -> Result<(), CheckError> {
        let step = &self.checks[at];
        let id = step.id;
        for &lit in step.clause {
            assert!(lit != 0, "a literal of an LRAT step is 0");
            assert!(lit != i32::MIN, "a literal of an LRAT step has no negation");
            if values.of_literal(lit) == 1 {
                // The clause has a literal and its negation, so it always holds.
                return Ok(());
            }
            values.make_true(-lit);
        }
        for &hint in step.hints {
            if hint < 0 {
                return Err(CheckError::RatStep { id });
            }
            let Some(hinted) = self.clause_of_hint(hint, at) else {
                return Err(CheckError::UnknownHint { id, hint });
            };
            let mut open = None;
            for &lit in hinted {
                match values.of_literal(lit) {
                    1 => return Err(CheckError::BadHint { id, hint }),
                    0 if open.is_some_and(|o| o != lit) => {
                        return Err(CheckError::BadHint { id, hint })
                    }
                    0 => open = Some(lit),
                    _ => {}
                }
            }
            match open {
                None => return Ok(()),
                Some(lit) => values.make_true(lit),
            }
        }
        Err(CheckError::NotImplied { id })
    }
}

/// The values of the variables during the check of one step: 1 for true, -1 for false.
#[derive(Default)]
struct Values {
    of: Vec<i8>,
    touched: Vec<usize>,
}

impl Values {
    /// 1 when `lit` is true, -1 when it is false, 0 when its variable has no value.
    fn of_literal(&self, lit: i32) -> i8 {
        let v = self
            .of
            .get(lit.unsigned_abs() as usize)
            .copied()
            .unwrap_or(0);
        if lit > 0 {
            v
        } else {
            -v
        }
    }

    fn make_true(&mut self, lit: i32) {
        let var = lit.unsigned_abs() as usize;
        if var >= self.of.len() {
            self.of.resize(var + 1, 0);
        }
        self.of[var] = if lit > 0 { 1 } else { -1 };
        self.touched.push(var);
    }

    fn clear(&mut self) {
        for &var in &self.touched {
            self.of[var] = 0;
        }
        self.touched.clear();
    }
}

/// Why a text is not a formula in the DIMACS CNF format or an LRAT proof.
#[derive(Debug, PartialEq, Eq)]
pub struct FormatError {
    /// The line, from 1.
    pub line: usize,
    pub reason: String,
}

/// The clauses of a formula in the DIMACS CNF format. A line that starts with `c` is a comment,
/// and the `p cnf` line is skipped. A clause ends with 0, and it can span lines. A line that
/// starts with `%` ends the formula, as in the SATLIB files.
pub fn parse_dimacs(text: &str) -> Result<Vec<Vec<i32>>, FormatError> {
    let mut clauses = Vec::new();
    let mut clause = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.starts_with('%') {
            break;
        }
        if line.starts_with('c') || line.starts_with('p') || line.is_empty() {
            continue;
        }
        for word in line.split_whitespace() {
            let lit = parse_number::<i32>(word, n + 1)?;
            check_literal(lit, n + 1)?;
            if lit == 0 {
                clauses.push(std::mem::take(&mut clause));
            } else {
                clause.push(lit);
            }
        }
    }
    if !clause.is_empty() {
        clauses.push(clause);
    }
    Ok(clauses)
}

/// The steps of an LRAT proof in the text format: one step on each line, `<id> <literals> 0
/// <hints> 0` to add a clause, or `<id> d <ids> 0` to delete clauses.
pub fn parse_lrat(text: &str) -> Result<Vec<Step>, FormatError> {
    let mut steps = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('c') {
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        let id = parse_number::<u64>(words[0], n + 1)?;
        let rest = &words[1..];
        if rest.first() == Some(&"d") {
            let ids = numbers_to_zero::<u64>(&rest[1..], n + 1)?.0;
            steps.push(Step::Delete { ids });
            continue;
        }
        let (clause, used) = numbers_to_zero::<i32>(rest, n + 1)?;
        for &lit in &clause {
            check_literal(lit, n + 1)?;
        }
        let (hints, _) = numbers_to_zero::<i64>(&rest[used..], n + 1)?;
        steps.push(Step::Add { id, clause, hints });
    }
    Ok(steps)
}

/// Gives the same steps as `parse_lrat`, with parts of `text` parsed on `threads` threads.
pub fn parse_lrat_on_threads(text: &str, threads: usize) -> Result<Vec<Step>, FormatError> {
    if threads <= 1 {
        return parse_lrat(text);
    }
    let parts = split_at_line_ends(text, threads);
    let parsed: Vec<Result<Vec<Step>, FormatError>> = std::thread::scope(|s| {
        let handles: Vec<_> = parts
            .iter()
            .map(|&part| s.spawn(move || parse_lrat(part)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .expect("a thread that parses an LRAT proof panicked")
            })
            .collect()
    });
    let mut steps = Vec::with_capacity(parsed.iter().map(|p| p.as_ref().map_or(0, Vec::len)).sum());
    let mut part_start = 0;
    for (part, result) in parts.iter().zip(parsed) {
        match result {
            Ok(part_steps) => steps.extend(part_steps),
            Err(e) => {
                // Each part before this one ends with a line end.
                let lines_before = text.as_bytes()[..part_start]
                    .iter()
                    .filter(|&&b| b == b'\n')
                    .count();
                return Err(FormatError {
                    line: lines_before + e.line,
                    reason: e.reason,
                });
            }
        }
        part_start += part.len();
    }
    Ok(steps)
}

/// Splits `text` into at most `parts` parts of about the same size. Each part but the last ends
/// with a line end.
fn split_at_line_ends(text: &str, parts: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    for k in 1..parts {
        let target = (text.len() * k / parts).max(start);
        let end = match text.as_bytes()[target..].iter().position(|&b| b == b'\n') {
            Some(i) => target + i + 1,
            None => text.len(),
        };
        if end > start {
            out.push(&text[start..end]);
            start = end;
        }
    }
    out.push(&text[start..]);
    out
}

/// The numbers of `words` up to the first 0, and the number of words that they and the 0 take.
fn numbers_to_zero<T: std::str::FromStr + PartialEq + Default>(
    words: &[&str],
    line: usize,
) -> Result<(Vec<T>, usize), FormatError> {
    let mut out = Vec::new();
    for (i, w) in words.iter().enumerate() {
        let x = parse_number::<T>(w, line)?;
        if x == T::default() {
            return Ok((out, i + 1));
        }
        out.push(x);
    }
    Err(FormatError {
        line,
        reason: "a list of numbers has no 0 at its end".to_string(),
    })
}

/// Refuses `i32::MIN` as a literal. The check negates literals, and `-i32::MIN` does not fit in
/// an `i32`.
fn check_literal(lit: i32, line: usize) -> Result<(), FormatError> {
    if lit == i32::MIN {
        return Err(FormatError {
            line,
            reason: format!("`{lit}` is not a literal: its negation does not fit in 32 bits"),
        });
    }
    Ok(())
}

fn parse_number<T: std::str::FromStr>(word: &str, line: usize) -> Result<T, FormatError> {
    word.parse::<T>().map_err(|_| FormatError {
        line,
        reason: format!("`{word}` is not a number"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(id: u64, clause: &[i32], hints: &[i64]) -> Step {
        Step::Add {
            id,
            clause: clause.to_vec(),
            hints: hints.to_vec(),
        }
    }

    /// x1, and not x1.
    fn contradiction() -> Vec<Vec<i32>> {
        vec![vec![1], vec![-1]]
    }

    /// (x1 or x2), not x1, and not x2.
    fn two_units() -> Vec<Vec<i32>> {
        vec![vec![1, 2], vec![-1], vec![-2]]
    }

    /// The answer of `check`. Each number of threads, with chunks of 1, 2 or 5 steps, must give
    /// the same answer.
    fn check_each_way(formula: &[Vec<i32>], steps: &[Step]) -> Result<(), CheckError> {
        let answer = check(formula, steps);
        for threads in [2, 3, 8] {
            for chunk in [1, 2, 5] {
                assert_eq!(
                    check_in_chunks(formula, steps, threads, chunk),
                    answer,
                    "{threads} threads, chunks of {chunk} steps"
                );
            }
        }
        answer
    }

    #[test]
    fn the_first_step_that_fails_gives_the_answer() {
        // About 1 step in 130 fails. Many threads check the steps in small chunks, so a thread
        // can find a later failed step before another thread finds an earlier one.
        let mut seed = 1u64;
        let mut proofs_with_a_failure = 0;
        for _ in 0..100 {
            let mut steps = Vec::new();
            let mut first = None;
            for id in 3..203 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // A step with the clause `x1` assumes that x1 is false. Then clause 1, `x1`, is
                // false, and clause 2, `not x1`, is true.
                let (step, error) = match (seed >> 33) % 400 {
                    0 => (add(id, &[1], &[2]), CheckError::BadHint { id, hint: 2 }),
                    1 => (add(id, &[2], &[]), CheckError::NotImplied { id }),
                    2 => (
                        add(id, &[1], &[1000]),
                        CheckError::UnknownHint { id, hint: 1000 },
                    ),
                    _ => {
                        steps.push(add(id, &[1], &[1]));
                        continue;
                    }
                };
                steps.push(step);
                first.get_or_insert(error);
            }
            steps.push(add(203, &[], &[1, 2]));
            proofs_with_a_failure += usize::from(first.is_some());
            let expected = first.map_or(Ok(()), Err);
            assert_eq!(check_each_way(&contradiction(), &steps), expected);
        }
        // Both kinds of proof occur.
        assert!(proofs_with_a_failure > 0 && proofs_with_a_failure < 100);
    }

    #[test]
    fn the_check_reads_no_hint_after_the_one_that_ends_it() {
        // Clauses 1 and 2 give a conflict, so the check stops before hint 99.
        assert_eq!(
            check_each_way(&contradiction(), &[add(3, &[], &[1, 2, 99])]),
            Ok(())
        );
        // Clause 1 has two literals with no value, and the check stops there.
        assert_eq!(
            check_each_way(&two_units(), &[add(4, &[], &[1, 99])]),
            Err(CheckError::BadHint { id: 4, hint: 1 })
        );
    }

    #[test]
    fn a_step_that_fails_comes_before_a_later_id_that_does_not_increase() {
        // Step 4 cites `not x1`, which is true, so it fails before the id 4 repeats.
        let steps = [add(4, &[1], &[2]), add(4, &[], &[2, 3, 1])];
        assert_eq!(
            check_each_way(&two_units(), &steps),
            Err(CheckError::BadHint { id: 4, hint: 2 })
        );
    }

    #[test]
    fn a_proof_of_the_empty_clause_is_valid() {
        assert_eq!(
            check_each_way(&contradiction(), &[add(3, &[], &[1, 2])]),
            Ok(())
        );
    }

    #[test]
    fn a_step_whose_hints_force_no_conflict_is_not_valid() {
        assert_eq!(
            check_each_way(&contradiction(), &[add(3, &[], &[1])]),
            Err(CheckError::NotImplied { id: 3 })
        );
    }

    #[test]
    fn a_hint_must_force_a_literal_when_the_check_reaches_it() {
        // In this order, clause 1 has two literals with no value when the check reaches it.
        assert_eq!(
            check_each_way(&two_units(), &[add(4, &[], &[1, 2, 3])]),
            Err(CheckError::BadHint { id: 4, hint: 1 })
        );
        assert_eq!(
            check_each_way(&two_units(), &[add(4, &[], &[2, 3, 1])]),
            Ok(())
        );
    }

    #[test]
    fn a_hint_that_is_true_is_not_valid() {
        // The step assumes that x1 is false, so `not x1` is true.
        assert_eq!(
            check_each_way(&two_units(), &[add(4, &[1], &[2])]),
            Err(CheckError::BadHint { id: 4, hint: 2 })
        );
    }

    #[test]
    fn a_learned_clause_can_be_a_hint_of_a_later_step() {
        // x1 follows from clauses 1 and 3. Then x1 and clause 2 give the empty clause.
        let steps = [add(4, &[1], &[3, 1]), add(5, &[], &[4, 2])];
        assert_eq!(check_each_way(&two_units(), &steps), Ok(()));
    }

    #[test]
    fn a_hint_must_name_an_older_clause_that_exists() {
        assert_eq!(
            check_each_way(&contradiction(), &[add(3, &[], &[1, 9])]),
            Err(CheckError::UnknownHint { id: 3, hint: 9 })
        );
        assert_eq!(
            check_each_way(&contradiction(), &[add(3, &[], &[1, 3])]),
            Err(CheckError::UnknownHint { id: 3, hint: 3 })
        );
        // Step 4 cites its own clause, `x1`, which the step assumes false.
        let steps = [add(4, &[1], &[4]), add(5, &[], &[4, 2])];
        assert_eq!(
            check_each_way(&two_units(), &steps),
            Err(CheckError::UnknownHint { id: 4, hint: 4 })
        );
        // Step 4 cites the clause of step 5.
        let steps = [
            add(4, &[1], &[5]),
            add(5, &[1], &[3, 1]),
            add(6, &[], &[5, 2]),
        ];
        assert_eq!(
            check_each_way(&two_units(), &steps),
            Err(CheckError::UnknownHint { id: 4, hint: 5 })
        );
    }

    #[test]
    fn a_deleted_clause_is_not_a_hint() {
        let steps = [Step::Delete { ids: vec![2] }, add(3, &[], &[1, 2])];
        assert_eq!(
            check_each_way(&contradiction(), &steps),
            Err(CheckError::UnknownHint { id: 3, hint: 2 })
        );
    }

    #[test]
    fn ids_must_increase() {
        assert_eq!(
            check_each_way(&contradiction(), &[add(2, &[], &[1])]),
            Err(CheckError::IdNotIncreasing { id: 2 })
        );
        let steps = [add(4, &[1], &[3, 1]), add(4, &[], &[4, 2])];
        assert_eq!(
            check_each_way(&two_units(), &steps),
            Err(CheckError::IdNotIncreasing { id: 4 })
        );
    }

    #[test]
    fn the_values_of_one_step_do_not_reach_the_next() {
        // The check of step 4 makes x1 false. If step 5 still saw that value, clause 4 would be
        // false, and step 5 would look valid.
        let steps = [add(4, &[1], &[3, 1]), add(5, &[], &[4])];
        assert_eq!(
            check_each_way(&two_units(), &steps),
            Err(CheckError::NotImplied { id: 5 })
        );
    }

    #[test]
    fn a_proof_must_reach_the_empty_clause() {
        assert_eq!(
            check_each_way(&two_units(), &[add(4, &[1], &[3, 1])]),
            Err(CheckError::NoEmptyClause)
        );
    }

    #[test]
    fn the_steps_after_the_empty_clause_are_not_checked() {
        // Step 4 has no hints, so it would fail.
        let steps = [add(3, &[], &[1, 2]), add(4, &[1], &[])];
        assert_eq!(check_each_way(&contradiction(), &steps), Ok(()));
    }

    #[test]
    fn a_rat_step_is_reported() {
        assert_eq!(
            check_each_way(&contradiction(), &[add(3, &[], &[-1])]),
            Err(CheckError::RatStep { id: 3 })
        );
    }

    #[test]
    fn a_repeated_literal_counts_once() {
        // Clause 1 forces x1, although x1 is in it twice.
        let formula = vec![vec![1, 1], vec![-1]];
        assert_eq!(check_each_way(&formula, &[add(3, &[], &[1, 2])]), Ok(()));
    }

    #[test]
    fn a_step_with_a_literal_and_its_negation_always_holds() {
        let steps = [add(4, &[1, -1], &[]), add(5, &[], &[2, 3, 1])];
        assert_eq!(check_each_way(&two_units(), &steps), Ok(()));
    }

    #[test]
    fn a_proof_parses_the_same_on_each_number_of_threads() {
        let text = "c a comment\n4 1 0 3 1 0\n\n4 d 3 0\r\n5 0 4 2 0\n6 2 0 1 0\n7 -2 0 3 0\n";
        let steps = parse_lrat(text).unwrap();
        assert_eq!(steps.len(), 5);
        for threads in 1..=8 {
            assert_eq!(parse_lrat_on_threads(text, threads), Ok(steps.clone()));
        }
        // The line of an error counts the lines of the parts before its part.
        let bad = "4 1 0 3 1 0\n5 0 4 2 0\n6 2 0 1 0\n7 x 0 3 0\n";
        for threads in 1..=8 {
            assert_eq!(
                parse_lrat_on_threads(bad, threads),
                Err(FormatError {
                    line: 4,
                    reason: "`x` is not a number".to_string()
                })
            );
        }
    }

    #[test]
    fn the_text_formats_parse() {
        let formula = parse_dimacs("c a comment\np cnf 2 3\n1 2 0\n-1\n0 -2 0\n").unwrap();
        assert_eq!(formula, two_units());
        let satlib = parse_dimacs("p cnf 2 3\n1 2 0\n-1 0\n-2 0\n%\n0\n").unwrap();
        assert_eq!(satlib, two_units());
        let steps = parse_lrat("4 1 0 3 1 0\n4 d 3 0\n5 0 4 2 0\n").unwrap();
        assert_eq!(
            steps,
            vec![
                add(4, &[1], &[3, 1]),
                Step::Delete { ids: vec![3] },
                add(5, &[], &[4, 2])
            ]
        );
        assert_eq!(check_each_way(&formula, &steps), Ok(()));
        assert_eq!(
            parse_lrat("4 1 x 0\n"),
            Err(FormatError {
                line: 1,
                reason: "`x` is not a number".to_string()
            })
        );
        assert!(parse_lrat("4 1 0 3\n").is_err());
    }

    #[test]
    fn a_literal_whose_negation_does_not_fit_is_a_format_error() {
        let no_negation = |line| FormatError {
            line,
            reason: "`-2147483648` is not a literal: its negation does not fit in 32 bits"
                .to_string(),
        };
        assert_eq!(parse_lrat("2 -2147483648 0 1 0\n"), Err(no_negation(1)));
        assert_eq!(
            parse_dimacs("p cnf 1 1\n1 -2147483648 0\n"),
            Err(no_negation(2))
        );
        // The literal next to it has a negation.
        assert_eq!(
            parse_lrat("2 -2147483647 0 1 0\n"),
            Ok(vec![add(2, &[-2147483647], &[1])])
        );
        assert_eq!(parse_dimacs("-2147483647 0\n"), Ok(vec![vec![-2147483647]]));
    }
}
