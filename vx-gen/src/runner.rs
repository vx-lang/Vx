//! `vx-gen run`: makes many programs in parallel and runs the oracles on each one. After all
//! cases ran, it confirms each finding, shrinks it and writes a report.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::choices::{Choices, SplitMix};
use crate::features::{Feature, Features};
use crate::gen::generate;
use crate::ir::Program;
use crate::mistakes::Mistake;
use crate::oracle::{Finding, Oracles, Outcome};
use crate::print::print;
use crate::reduce::reduce;
use crate::shape::refine_key;
use crate::shrink::{shrink, Candidate};
use crate::validate::validate;
use crate::variants::Variant;

pub struct RunConfig {
    pub oracles: Oracles,
    pub cases: usize,
    pub jobs: usize,
    pub seed: u64,
    pub out: PathBuf,
    pub require: Features,
    /// The most `vxc` runs to shrink one finding.
    pub shrink_budget: usize,
    /// When set, each case changes these known decisions a little, instead of starting from
    /// nothing. See `Choices::mutated`.
    pub around: Option<Vec<u32>>,
}

/// The seed of case `i` of a run with seed `seed`.
pub fn case_seed(seed: u64, i: usize) -> u64 {
    SplitMix::new(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).next_u64()
}

#[derive(Default, Clone, Copy)]
struct Counts {
    programs: u64,
    valid: u64,
    failed: u64,
    declined: u64,
}

impl Counts {
    fn add(&mut self, o: &Outcome) {
        self.programs += 1;
        self.valid += o.valid as u64;
        self.failed += o.finding.is_some() as u64;
        self.declined += o.declined.is_some() as u64;
    }

    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "programs": self.programs,
            "valid": self.valid,
            "failed": self.failed,
            "declined": self.declined,
        })
    }
}

#[derive(Default)]
struct Report {
    total: Counts,
    /// Cases where the generator could not finish a valid program. They are not checked.
    gave_up: u64,
    by_feature: BTreeMap<&'static str, Counts>,
    by_pair: BTreeMap<String, Counts>,
    decline_reasons: BTreeMap<String, u64>,
    findings: BTreeMap<String, FindingRecord>,
}

/// How many of the smallest case numbers of a finding are kept, to confirm it.
const CASES_TO_KEEP: usize = 3;

struct FindingRecord {
    /// The finding of one of its programs.
    finding: Finding,
    /// How many programs gave it.
    programs: u64,
    /// The smallest case numbers that gave it.
    cases: BTreeSet<usize>,
    /// The case that gave it again when it ran alone. It is the one that is shrunk.
    chosen: Option<usize>,
}

impl Report {
    fn add(&mut self, features: Features, o: &Outcome) {
        self.total.add(o);
        let list = features.list();
        for (n, a) in list.iter().enumerate() {
            self.by_feature.entry(a.name()).or_default().add(o);
            for b in &list[n + 1..] {
                let pair = format!("{}+{}", a.name(), b.name());
                self.by_pair.entry(pair).or_default().add(o);
            }
        }
        if let Some(d) = &o.declined {
            *self.decline_reasons.entry(d.clone()).or_default() += 1;
        }
    }

    fn json(&self) -> serde_json::Value {
        // Every feature and pair is listed, also with a count of 0: a 0 shows a gap in the
        // generator.
        let mut by_feature = serde_json::Map::new();
        let mut by_pair = serde_json::Map::new();
        for (n, a) in Feature::ALL.iter().enumerate() {
            let c = self.by_feature.get(a.name()).copied().unwrap_or_default();
            by_feature.insert(a.name().to_string(), c.json());
            for b in &Feature::ALL[n + 1..] {
                let pair = format!("{}+{}", a.name(), b.name());
                let c = self.by_pair.get(&pair).copied().unwrap_or_default();
                by_pair.insert(pair, c.json());
            }
        }
        let findings: serde_json::Map<String, serde_json::Value> = self
            .findings
            .iter()
            .map(|(k, r)| {
                let v = serde_json::json!({
                    "programs": r.programs,
                    "folder": folder_name(&r.finding),
                    "case": r.chosen,
                    "happened_again_alone": r.chosen.is_some(),
                });
                (k.clone(), v)
            })
            .collect();
        serde_json::json!({
            "total": self.total.json(),
            "generator_gave_up": self.gave_up,
            "findings": findings,
            "decline_reasons": self.decline_reasons,
            "by_feature": by_feature,
            "by_pair": by_pair,
        })
    }
}

/// Runs the oracles on `prog`, and on each variant of it when `prog` passes.
///
/// With `focus`, it runs only what can give the finding with that key again. The shrinker
/// uses this to save time.
pub fn evaluate(oracles: &Oracles, prog: &Program, work: &Path, focus: Option<&str>) -> Outcome {
    let check_only = Oracles {
        codegen: false,
        ..oracles.clone()
    };
    let focus_variant = focus.and_then(|k| k.strip_prefix("variant "));
    let src = print(prog);
    let mut outcome = match focus {
        Some(k)
            if k.starts_with("valid ")
                || k.starts_with("mistake accepted: ")
                || focus_variant.is_some() =>
        {
            check_only.check(&src, work)
        }
        _ => oracles.check(&src, work),
    };
    if let Some(f) = outcome.finding.as_mut().filter(|f| f.oracle == "valid") {
        f.key = refine_key(&f.key, &f.output, prog);
    }
    let focus_mistake_key = focus.is_some_and(|k| k.starts_with("mistake accepted: "));
    if outcome.finding.is_some()
        || (focus.is_some() && focus_variant.is_none() && !focus_mistake_key)
    {
        return outcome;
    }
    let focus_mistake = focus.and_then(|k| k.strip_prefix("mistake accepted: "));
    for v in Variant::ALL {
        if focus_mistake.is_some()
            || focus_variant.is_some_and(|k| !k.starts_with(&format!("{}:", v.name())))
        {
            continue;
        }
        let Some(changed) = v.apply(prog) else {
            continue;
        };
        if let Err(e) = validate(&changed) {
            // A bug in vx-gen. The variant does not go to vxc, and the report shows the bug.
            return Outcome::failed(Finding::new(
                "vx-gen",
                format!("vx-gen made a variant {} that is not valid", v.name()),
                "vx-gen print".to_string(),
                format!("{e}\n\n{}", print(&changed)),
            ));
        }
        if let Some(f) = check_only.check(&print(&changed), work).finding {
            let key = refine_key(&f.key, &f.output, &changed);
            return Outcome {
                finding: Some(Finding::new(
                    "variant",
                    format!("variant {}: {}", v.name(), key),
                    format!("{} (on variant.vx)", f.command),
                    f.output,
                )),
                ..outcome
            };
        }
    }
    for m in Mistake::ALL {
        if focus_variant.is_some() || focus_mistake.is_some_and(|k| k != m.name()) {
            continue;
        }
        let Some(wrong) = m.apply(prog) else {
            continue;
        };
        if validate(&wrong).is_ok() {
            // A bug in vx-gen: the mistake broke no rule of the generator.
            return Outcome::failed(Finding::new(
                "vx-gen",
                format!("vx-gen put a mistake {} that breaks no rule", m.name()),
                "vx-gen print".to_string(),
                print(&wrong),
            ));
        }
        let src = print(&wrong);
        if check_only.check(&src, work).finding.is_none() {
            return Outcome {
                finding: Some(Finding::new(
                    "mistake",
                    format!("mistake accepted: {}", m.name()),
                    "vxc p.vx --action audit (on mistake.vx)".to_string(),
                    src,
                )),
                ..outcome
            };
        }
    }
    outcome
}

/// A short, stable folder name for a finding key.
fn folder_name(f: &Finding) -> String {
    // FNV-1a, so the name does not depend on the version of the standard library.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in f.key.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    format!("{}-{:08x}", f.oracle, h as u32)
}

pub fn run(cfg: &RunConfig) -> std::io::Result<()> {
    std::fs::create_dir_all(&cfg.out)?;
    let next = AtomicUsize::new(0);
    let report = Mutex::new(Report::default());
    std::thread::scope(|scope| {
        for job in 0..cfg.jobs {
            let work = cfg.out.join("work").join(format!("job{job}"));
            let (next, report) = (&next, &report);
            scope.spawn(move || worker(cfg, &work, next, report));
        }
    });
    let mut report = report.into_inner().expect("a worker panicked");
    confirm_findings(cfg, &mut report);
    shrink_findings(cfg, &report);
    let path = cfg.out.join("report.json");
    let text = serde_json::to_string_pretty(&report.json()).expect("the report is valid JSON");
    std::fs::write(&path, text + "\n")?;
    let _ = std::fs::remove_dir_all(cfg.out.join("work"));
    print_summary(&report, &path);
    Ok(())
}

/// The program of case `i`, or None when the generator gave up on it.
fn case_program(cfg: &RunConfig, i: usize) -> Option<(Program, Features, Vec<u32>)> {
    let mut c = match &cfg.around {
        Some(base) => Choices::mutated(base, case_seed(cfg.seed, i)),
        None => Choices::random(case_seed(cfg.seed, i)),
    };
    let (prog, features) = generate(&mut c, cfg.require)?;
    Some((prog, features, c.used()))
}

/// Runs the cases. A worker only records each failure. The shrinking happens after all cases
/// ran, so the result does not depend on which job finished first.
fn worker(cfg: &RunConfig, work: &Path, next: &AtomicUsize, report: &Mutex<Report>) {
    loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= cfg.cases {
            return;
        }
        let Some((prog, features, _)) = case_program(cfg, i) else {
            report.lock().expect("a worker panicked").gave_up += 1;
            continue;
        };
        let outcome = match validate(&prog) {
            // A bug in vx-gen. The program does not go to vxc, and the report shows the bug.
            Err(e) => Outcome::failed(Finding::new(
                "vx-gen",
                "vx-gen made a program that is not valid".to_string(),
                format!("vx-gen print --seed {} --case {i}", cfg.seed),
                format!("{e}\n\n{}", print(&prog)),
            )),
            Ok(()) => evaluate(&cfg.oracles, &prog, work, None),
        };
        let mut r = report.lock().expect("a worker panicked");
        r.add(features, &outcome);
        if let Some(f) = &outcome.finding {
            let entry = r
                .findings
                .entry(f.key.clone())
                .or_insert_with(|| FindingRecord {
                    finding: f.clone(),
                    programs: 0,
                    cases: BTreeSet::new(),
                    chosen: None,
                });
            entry.programs += 1;
            entry.cases.insert(i);
            // Keep only the smallest case numbers. One of them is shrunk.
            while entry.cases.len() > CASES_TO_KEEP {
                entry.cases.pop_last();
            }
        }
        if (i + 1).is_multiple_of(100) {
            let t = r.total;
            eprintln!(
                "{} programs: {} valid, {} failed, {} declined by the flat code generator, {} finding keys",
                t.programs, t.valid, t.failed, t.declined, r.findings.len()
            );
        }
    }
}

/// For each finding, the smallest case number whose program gives the finding again, when it
/// runs alone. A finding that no kept case gives again (for example a timeout on a busy machine)
/// keeps `chosen = None`, and the report says so.
fn confirm_findings(cfg: &RunConfig, report: &mut Report) {
    let work = cfg.out.join("work").join("confirm");
    for (key, rec) in report.findings.iter_mut() {
        if rec.finding.oracle == "vx-gen" {
            // Not a finding about vxc: its program is printed in the report folder unshrunk.
            continue;
        }
        rec.chosen = rec.cases.iter().copied().find(|i| {
            case_program(cfg, *i).is_some_and(|(prog, _, _)| {
                let f = evaluate(&cfg.oracles, &prog, &work, Some(key)).finding;
                f.is_some_and(|f| &f.key == key)
            })
        });
        if rec.chosen.is_none() {
            eprintln!("did not happen again when run alone: {key}");
        }
    }
}

/// Shrinks the chosen case of each finding. The findings are shrunk in parallel, and each one
/// on its own, so the result is the same with any number of jobs.
fn shrink_findings(cfg: &RunConfig, report: &Report) {
    let todo: Vec<(&FindingRecord, usize)> = report
        .findings
        .values()
        .filter_map(|r| r.chosen.map(|i| (r, i)))
        .collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for job in 0..cfg.jobs.min(todo.len()) {
            let work = cfg.out.join("work").join(format!("shrink{job}"));
            let (next, todo) = (&next, &todo);
            scope.spawn(move || loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some((rec, i)) = todo.get(k) else {
                    return;
                };
                let f = &rec.finding;
                eprintln!("shrinking: {}", f.key);
                let (_, _, choices) = case_program(cfg, *i).expect("a chosen case makes a program");
                let original = print(&case_program(cfg, *i).expect("the same case").0);
                let small = shrink_finding(
                    &cfg.oracles,
                    cfg.require,
                    &work,
                    &f.key,
                    &choices,
                    cfg.shrink_budget,
                );
                let dir = cfg.out.join(folder_name(f));
                let origin = format!("seed {} (case {i})", cfg.seed);
                let result = write_finding(&cfg.oracles, &work, &dir, f, &small, &origin)
                    .and_then(|_| std::fs::write(dir.join("original.vx"), &original));
                if let Err(e) = result {
                    eprintln!("cannot save the finding in {}: {e}", dir.display());
                }
            });
        }
    });
}

/// A shrunk finding: the shrunk decisions, the program that they make, and the program after
/// the second step of shrinking.
pub struct Shrunk {
    pub require: Features,
    pub choices: Vec<u32>,
    pub features: Features,
    /// The program after the first step only. The second step can change the shape of a
    /// finding into another shape with the same key, so this one is kept too.
    pub first_step: Program,
    pub program: Program,
}

/// Shrinks the program of `choices`, which gave the finding `key`. First the decisions, then the
/// program itself. Each step may use `budget` runs of the oracles.
pub fn shrink_finding(
    oracles: &Oracles,
    require: Features,
    work: &Path,
    key: &str,
    choices: &[u32],
    budget: usize,
) -> Shrunk {
    let first = {
        let mut c = Choices::replay(choices);
        let (prog, _) =
            generate(&mut c, require).expect("the decisions of a finding make a program");
        evaluate(oracles, &prog, work, Some(key)).finding
    };
    let run = |data: &[u32]| {
        let mut c = Choices::replay(data);
        let prog = generate(&mut c, require);
        (prog, c)
    };
    let (_, c) = run(choices);
    let start = Candidate {
        data: c.used(),
        spans: c.spans(),
    };
    let same = |prog: &Program| {
        let again = evaluate(oracles, prog, work, Some(key)).finding;
        match (&first, again) {
            (Some(first), Some(again)) => first.same_as(&again),
            _ => false,
        }
    };
    let small = shrink(start, budget, |candidate| {
        let (prog, c) = run(candidate);
        same(&prog?.0).then(|| Candidate {
            data: c.used(),
            spans: c.spans(),
        })
    });
    let (Some((prog, features)), _) = run(&small) else {
        panic!("the shrunk decisions of a finding make a program");
    };
    let program = reduce(prog.clone(), budget, same);
    Shrunk {
        require,
        choices: small,
        features,
        first_step: prog,
        program,
    }
}

/// Writes `p.vx`, `choices.txt` and `finding.txt` for a shrunk finding.
pub fn write_finding(
    oracles: &Oracles,
    work: &Path,
    dir: &Path,
    f: &Finding,
    s: &Shrunk,
    origin: &str,
) -> std::io::Result<()> {
    let src = print(&s.program);
    // Run the oracles again on the shrunk program, for its output.
    let again = evaluate(oracles, &s.program, work, Some(&f.key)).finding;
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("p.vx"), &src)?;
    std::fs::write(dir.join("first_step.vx"), print(&s.first_step))?;
    if let Some(name) = f.key.strip_prefix("mistake accepted: ") {
        let mistake = Mistake::ALL.into_iter().find(|m| m.name() == name);
        if let Some(wrong) = mistake.and_then(|m| m.apply(&s.program)) {
            std::fs::write(dir.join("mistake.vx"), print(&wrong))?;
        }
    }
    if let Some(name) = f.key.strip_prefix("variant ") {
        let variant = Variant::ALL
            .into_iter()
            .find(|v| name.starts_with(&format!("{}:", v.name())));
        if let Some(changed) = variant.and_then(|v| v.apply(&s.program)) {
            std::fs::write(dir.join("variant.vx"), print(&changed))?;
        }
    }
    let numbers: Vec<String> = s.choices.iter().map(u32::to_string).collect();
    std::fs::write(dir.join("choices.txt"), numbers.join(",") + "\n")?;
    let names = |fs: Features| -> String {
        let n: Vec<&str> = fs.list().iter().map(|f| f.name()).collect();
        n.join(",")
    };
    let output = again.as_ref().map_or("", |a| a.output.as_str());
    let info = format!(
        "key: {}\ncommand: {}\nrequire: {}\nfeatures: {}\nfrom: {origin}\n\n\
         p.vx is the program after both steps of shrinking. first_step.vx is the program \
         after the first step only, and choices.txt makes it. The second step can turn the \
         shape of a finding into another shape with the same key.\n\n{output}",
        f.key,
        f.command,
        names(s.require),
        names(s.features),
    );
    std::fs::write(dir.join("finding.txt"), info)?;
    if again.as_ref().map(|a| &a.key) != Some(&f.key) {
        eprintln!(
            "the shrunk program in {} did not give the same finding again.",
            dir.display()
        );
    }
    Ok(())
}

fn print_summary(r: &Report, path: &Path) {
    let t = r.total;
    eprintln!(
        "\n{} programs: {} valid, {} failed, {} declined by the flat code generator.",
        t.programs, t.valid, t.failed, t.declined
    );
    if r.gave_up > 0 {
        eprintln!(
            "The generator gave up on {} cases, and did not check them.",
            r.gave_up
        );
    }
    if r.findings.is_empty() {
        eprintln!("No findings.");
    }
    for (key, rec) in &r.findings {
        let again = if rec.chosen.is_some() {
            ""
        } else {
            "  (did not happen again alone)"
        };
        eprintln!(
            "{:6}  {}  {key}{again}",
            rec.programs,
            folder_name(&rec.finding)
        );
    }
    eprintln!("The report is in {}.", path.display());
}
