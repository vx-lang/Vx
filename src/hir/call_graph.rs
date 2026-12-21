//===- call_graph.rs - Vx Compiler -----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A function call graph, for the passes that read facts about each function from its body before
// any body is checked. Such a pass reads its callees' facts, so it must process a callee before
// its callers and may analyse independent components at the same time. The graph is split into
// strongly connected components, and the components into dependency levels.
//
//===----------------------------------------------------------------------===//

use crate::symbol::Symbol;
use crate::syntax::{Expr, Function};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// The functions of one inference pass, as a call graph. `callees` is the forward adjacency and
/// `callers` the reverse; both hold only names that participate in the pass.
pub(crate) struct CallGraph {
    pub(crate) callees: HashMap<Symbol, HashSet<Symbol>>,
    pub(crate) callers: HashMap<Symbol, HashSet<Symbol>>,
}

impl CallGraph {
    pub(crate) fn new(functions: &[&Function]) -> Self {
        let function_names: HashSet<Symbol> = functions.iter().map(|f| f.name.clone()).collect();

        let mut callees = HashMap::new();
        let mut callers = HashMap::new();

        for name in &function_names {
            callees.insert(name.clone(), HashSet::new());
            callers.insert(name.clone(), HashSet::new());
        }

        for func in functions {
            let fn_callees = Self::collect_callees(func);

            let fn_callees: HashSet<Symbol> = fn_callees
                .into_iter()
                .filter(|name| function_names.contains(name))
                .collect();

            for callee in &fn_callees {
                callers
                    .get_mut(callee)
                    .expect("callee must be a graph node")
                    .insert(func.name.clone());
            }

            callees.insert(func.name.clone(), fn_callees);
        }

        Self { callees, callers }
    }

    fn collect_callees(f: &Function) -> HashSet<Symbol> {
        let mut found = HashSet::new();

        crate::syntax::visit_exprs_pruned(&f.body, &mut |expr| match expr {
            Expr::Closure(_) => false,
            Expr::FunctionCall(call) => {
                found.insert(call.name.clone());
                true
            }
            _ => true,
        });

        found
    }

    pub(crate) fn strongly_connected_components(&self) -> Vec<Vec<Symbol>> {
        // Number the functions so the shared, iterative Tarjan walk can read the
        // graph as an adjacency list, then put the names back.
        let names: Vec<Symbol> = self.callees.keys().cloned().collect();
        let index: HashMap<Symbol, usize> = names
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, name)| (name, i))
            .collect();
        let succ: Vec<Vec<usize>> = names
            .iter()
            .map(|name| {
                self.callees[name]
                    .iter()
                    .filter_map(|callee| index.get(callee).copied())
                    .collect()
            })
            .collect();

        crate::hir::check::capacity_fold::tarjan_sccs(&succ)
            .into_iter()
            .map(|component| component.into_iter().map(|i| names[i].clone()).collect())
            .collect()
    }

    /// Group the components into dependency levels for an inference pass. A level is a set of
    /// components that depend only on components in earlier levels, so every component in one
    /// level can be analysed at the same time; that is what makes a parallel run safe.
    pub(crate) fn dependency_levels(&self, components: &[Vec<Symbol>]) -> Vec<Vec<usize>> {
        // Map every function to its SCC index.
        let mut component_of = HashMap::new();

        for (index, component) in components.iter().enumerate() {
            for name in component {
                component_of.insert(name.clone(), index);
            }
        }

        // Component -> Dependencies
        let mut dependencies: Vec<HashSet<usize>> = vec![HashSet::new(); components.len()];

        // Dependency -> Dependent components
        let mut component_callers: Vec<HashSet<usize>> = vec![HashSet::new(); components.len()];

        for (caller, callees) in &self.callees {
            let caller_idx = component_of[caller];

            for callee in callees {
                let callee_idx = component_of[callee];

                // Ignore dependencies within the same SCC.
                if caller_idx != callee_idx {
                    dependencies[caller_idx].insert(callee_idx);
                }
            }
        }

        for (callee, callers) in &self.callers {
            let callee_idx = component_of[callee];

            for caller in callers {
                let caller_idx = component_of[caller];

                // Ignore callers within the same SCC.
                if caller_idx != callee_idx {
                    component_callers[callee_idx].insert(caller_idx);
                }
            }
        }

        // Number of unresolved dependencies per component.
        let mut remaining: Vec<usize> = dependencies.iter().map(|deps| deps.len()).collect();

        // Initially ready: components with no dependencies.
        let mut ready: Vec<usize> = remaining
            .iter()
            .enumerate()
            .filter_map(|(index, &count)| (count == 0).then_some(index))
            .collect();

        let mut levels = Vec::new();
        let mut processed = 0;

        while !ready.is_empty() {
            levels.push(ready.clone());

            let mut next = Vec::new();

            for completed in ready {
                processed += 1;

                for caller in &component_callers[completed] {
                    remaining[*caller] -= 1;

                    if remaining[*caller] == 0 {
                        next.push(*caller);
                    }
                }
            }

            ready = next;
        }

        assert_eq!(
            processed,
            components.len(),
            "SCC condensation graph must be acyclic"
        );

        levels
    }
}

/// Analyse the components of one dependency level, on the thread pool when `parallel` is set.
/// The components in a level are independent, so each closure call may read the same state.
pub(crate) fn run_level<T, F>(level: &[usize], parallel: bool, f: F) -> Vec<T>
where
    F: Fn(usize) -> T + Sync,
    T: Send,
{
    if parallel {
        level.par_iter().map(|&index| f(index)).collect()
    } else {
        level.iter().map(|&index| f(index)).collect()
    }
}
