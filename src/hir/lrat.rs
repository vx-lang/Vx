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

use std::collections::HashMap;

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
    let mut clauses: HashMap<u64, Vec<i32>> = HashMap::new();
    for (i, c) in formula.iter().enumerate() {
        clauses.insert(i as u64 + 1, c.clone());
    }
    let mut last_id = formula.len() as u64;
    let mut values = Values::default();
    for step in steps {
        match step {
            Step::Delete { ids } => {
                for id in ids {
                    clauses.remove(id);
                }
            }
            Step::Add { id, clause, hints } => {
                if *id <= last_id {
                    return Err(CheckError::IdNotIncreasing { id: *id });
                }
                last_id = *id;
                check_step(*id, clause, hints, &clauses, &mut values)?;
                if clause.is_empty() {
                    return Ok(());
                }
                clauses.insert(*id, clause.clone());
            }
        }
    }
    Err(CheckError::NoEmptyClause)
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

/// Checks one step by unit propagation: each literal of `clause` is false, each hint but the last
/// forces one literal, and then a hint has only false literals.
fn check_step(
    id: u64,
    clause: &[i32],
    hints: &[i64],
    clauses: &HashMap<u64, Vec<i32>>,
    values: &mut Values,
) -> Result<(), CheckError> {
    let result = propagate_hints(id, clause, hints, clauses, values);
    values.clear();
    result
}

fn propagate_hints(
    id: u64,
    clause: &[i32],
    hints: &[i64],
    clauses: &HashMap<u64, Vec<i32>>,
    values: &mut Values,
) -> Result<(), CheckError> {
    for &lit in clause {
        assert!(lit != 0, "a literal of an LRAT step is 0");
        if values.of_literal(lit) == 1 {
            // The clause has a literal and its negation, so it always holds.
            return Ok(());
        }
        values.make_true(-lit);
    }
    for &hint in hints {
        if hint < 0 {
            return Err(CheckError::RatStep { id });
        }
        let Some(hinted) = clauses.get(&(hint as u64)) else {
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
        let (hints, _) = numbers_to_zero::<i64>(&rest[used..], n + 1)?;
        steps.push(Step::Add { id, clause, hints });
    }
    Ok(steps)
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

    #[test]
    fn a_proof_of_the_empty_clause_is_valid() {
        assert_eq!(check(&contradiction(), &[add(3, &[], &[1, 2])]), Ok(()));
    }

    #[test]
    fn a_step_whose_hints_force_no_conflict_is_not_valid() {
        assert_eq!(
            check(&contradiction(), &[add(3, &[], &[1])]),
            Err(CheckError::NotImplied { id: 3 })
        );
    }

    #[test]
    fn a_hint_must_force_a_literal_when_the_check_reaches_it() {
        // In this order, clause 1 has two literals with no value when the check reaches it.
        assert_eq!(
            check(&two_units(), &[add(4, &[], &[1, 2, 3])]),
            Err(CheckError::BadHint { id: 4, hint: 1 })
        );
        assert_eq!(check(&two_units(), &[add(4, &[], &[2, 3, 1])]), Ok(()));
    }

    #[test]
    fn a_hint_that_is_true_is_not_valid() {
        // The step assumes that x1 is false, so `not x1` is true.
        assert_eq!(
            check(&two_units(), &[add(4, &[1], &[2])]),
            Err(CheckError::BadHint { id: 4, hint: 2 })
        );
    }

    #[test]
    fn a_learned_clause_can_be_a_hint_of_a_later_step() {
        // x1 follows from clauses 1 and 3. Then x1 and clause 2 give the empty clause.
        let steps = [add(4, &[1], &[3, 1]), add(5, &[], &[4, 2])];
        assert_eq!(check(&two_units(), &steps), Ok(()));
    }

    #[test]
    fn a_hint_must_name_an_older_clause_that_exists() {
        assert_eq!(
            check(&contradiction(), &[add(3, &[], &[1, 9])]),
            Err(CheckError::UnknownHint { id: 3, hint: 9 })
        );
        assert_eq!(
            check(&contradiction(), &[add(3, &[], &[1, 3])]),
            Err(CheckError::UnknownHint { id: 3, hint: 3 })
        );
    }

    #[test]
    fn a_deleted_clause_is_not_a_hint() {
        let steps = [Step::Delete { ids: vec![2] }, add(3, &[], &[1, 2])];
        assert_eq!(
            check(&contradiction(), &steps),
            Err(CheckError::UnknownHint { id: 3, hint: 2 })
        );
    }

    #[test]
    fn ids_must_increase() {
        assert_eq!(
            check(&contradiction(), &[add(2, &[], &[1])]),
            Err(CheckError::IdNotIncreasing { id: 2 })
        );
        let steps = [add(4, &[1], &[3, 1]), add(4, &[], &[4, 2])];
        assert_eq!(
            check(&two_units(), &steps),
            Err(CheckError::IdNotIncreasing { id: 4 })
        );
    }

    #[test]
    fn the_values_of_one_step_do_not_reach_the_next() {
        // The check of step 4 makes x1 false. If step 5 still saw that value, clause 4 would be
        // false, and step 5 would look valid.
        let steps = [add(4, &[1], &[3, 1]), add(5, &[], &[4])];
        assert_eq!(
            check(&two_units(), &steps),
            Err(CheckError::NotImplied { id: 5 })
        );
    }

    #[test]
    fn a_proof_must_reach_the_empty_clause() {
        assert_eq!(
            check(&two_units(), &[add(4, &[1], &[3, 1])]),
            Err(CheckError::NoEmptyClause)
        );
    }

    #[test]
    fn a_rat_step_is_reported() {
        assert_eq!(
            check(&contradiction(), &[add(3, &[], &[-1])]),
            Err(CheckError::RatStep { id: 3 })
        );
    }

    #[test]
    fn a_repeated_literal_counts_once() {
        // Clause 1 forces x1, although x1 is in it twice.
        let formula = vec![vec![1, 1], vec![-1]];
        assert_eq!(check(&formula, &[add(3, &[], &[1, 2])]), Ok(()));
    }

    #[test]
    fn a_step_with_a_literal_and_its_negation_always_holds() {
        let steps = [add(4, &[1, -1], &[]), add(5, &[], &[2, 3, 1])];
        assert_eq!(check(&two_units(), &steps), Ok(()));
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
        assert_eq!(check(&formula, &steps), Ok(()));
        assert_eq!(
            parse_lrat("4 1 x 0\n"),
            Err(FormatError {
                line: 1,
                reason: "`x` is not a number".to_string()
            })
        );
        assert!(parse_lrat("4 1 0 3\n").is_err());
    }
}
