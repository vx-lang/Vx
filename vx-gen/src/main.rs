use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::{Parser, Subcommand};
use vx_gen::choices::Choices;
use vx_gen::features::Features;
use vx_gen::gen::generate;
use vx_gen::oracle::{Finding, Oracles};
use vx_gen::print::print;
use vx_gen::runner::{case_seed, run, shrink_finding, write_finding, RunConfig};

#[derive(Parser)]
#[command(about = "Generates random valid Vx programs and checks vxc on them")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Make programs, run the oracles on each one, and save each new finding.
    Run {
        /// The vxc to test.
        #[arg(long, default_value = "target/release/vxc")]
        vxc: PathBuf,
        #[arg(long, default_value_t = 1000)]
        cases: usize,
        /// The number of programs checked at the same time. The default leaves 2 cores idle.
        #[arg(long)]
        jobs: Option<usize>,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// The folder for the findings and report.json.
        #[arg(long, default_value = "vx-gen-findings")]
        out: PathBuf,
        /// Features that every program must use, for example `field_of_call,untyped_lets`.
        #[arg(long, default_value = "")]
        require: String,
        /// Run only the check (`--action audit`), not the two code generators.
        #[arg(long)]
        no_codegen: bool,
        /// The most vxc runs to shrink one finding.
        #[arg(long, default_value_t = 150)]
        shrink_budget: usize,
        /// The most seconds for one vxc command.
        #[arg(long, default_value_t = 60)]
        timeout: u64,
        /// Start each case from this known program, with a few small changes: a choices.txt
        /// file, or a finding folder that has one. It must come from this version of vx-gen.
        #[arg(long)]
        around: Option<PathBuf>,
    },
    /// Shrink a saved finding again, for example with a bigger budget. This replaces its p.vx,
    /// choices.txt and finding.txt.
    Shrink {
        /// The folder of the finding.
        folder: PathBuf,
        #[arg(long, default_value = "target/release/vxc")]
        vxc: PathBuf,
        #[arg(long, default_value_t = 500)]
        budget: usize,
        #[arg(long, default_value_t = 60)]
        timeout: u64,
    },
    /// Print one program: case `--case` of the run with `--seed`, or the program of a
    /// `choices.txt` file.
    Print {
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        case: usize,
        #[arg(long)]
        choices: Option<PathBuf>,
        #[arg(long, default_value = "")]
        require: String,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Cmd::Run {
            vxc,
            cases,
            jobs,
            seed,
            out,
            require,
            no_codegen,
            shrink_budget,
            timeout,
            around,
        } => {
            let require = Features::parse(&require).unwrap_or_else(|e| exit_with(&e));
            if !vxc.is_file() {
                exit_with(&format!(
                    "cannot find vxc at {}. Build it, or give its path with --vxc.",
                    vxc.display()
                ));
            }
            let jobs = jobs.unwrap_or_else(|| {
                let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
                cores.saturating_sub(2).max(1)
            });
            let vxc = std::fs::canonicalize(&vxc).expect("vxc exists");
            let cfg = RunConfig {
                oracles: Oracles {
                    vxc,
                    codegen: !no_codegen,
                    timeout: Duration::from_secs(timeout),
                },
                cases,
                jobs,
                seed,
                out,
                require,
                shrink_budget,
                around: around.map(|p| {
                    let file = if p.is_dir() { p.join("choices.txt") } else { p };
                    read_choices(&file)
                }),
            };
            if let Err(e) = run(&cfg) {
                exit_with(&format!("the run stopped: {e}"));
            }
        }
        Cmd::Shrink {
            folder,
            vxc,
            budget,
            timeout,
        } => shrink_again(&folder, &vxc, budget, timeout),
        Cmd::Print {
            seed,
            case,
            choices,
            require,
        } => {
            let require = Features::parse(&require).unwrap_or_else(|e| exit_with(&e));
            let mut c = match choices {
                Some(path) => Choices::replay(&read_choices(&path)),
                None => Choices::random(case_seed(seed, case)),
            };
            let Some((prog, features)) = generate(&mut c, require) else {
                exit_with("the generator gave up on this case: it could not make a valid program")
            };
            let names: Vec<&str> = features.list().iter().map(|f| f.name()).collect();
            eprintln!("features: {}", names.join(","));
            print!("{}", print(&prog));
        }
    }
}

fn read_choices(path: &Path) -> Vec<u32> {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| exit_with(&format!("cannot read {}: {e}", path.display())));
    let numbers: Result<Vec<u32>, _> = text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect();
    numbers
        .unwrap_or_else(|e| exit_with(&format!("{} is not a list of numbers: {e}", path.display())))
}

/// The value of the line `name: value` in a finding.txt.
fn info_line<'a>(info: &'a str, name: &str) -> &'a str {
    let prefix = format!("{name}: ");
    info.lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| exit_with(&format!("finding.txt has no '{name}:' line")))
}

fn shrink_again(folder: &Path, vxc: &Path, budget: usize, timeout: u64) {
    let info = std::fs::read_to_string(folder.join("finding.txt")).unwrap_or_else(|e| {
        exit_with(&format!(
            "cannot read finding.txt in {}: {e}",
            folder.display()
        ))
    });
    let key = info_line(&info, "key").to_string();
    let command = info_line(&info, "command").to_string();
    let origin = info_line(&info, "from").to_string();
    let require = Features::parse(info_line(&info, "require")).unwrap_or_else(|e| exit_with(&e));
    let choices = read_choices(&folder.join("choices.txt"));
    let vxc = std::fs::canonicalize(vxc)
        .unwrap_or_else(|e| exit_with(&format!("cannot find vxc at {}: {e}", vxc.display())));
    let oracles = Oracles {
        vxc,
        codegen: true,
        timeout: Duration::from_secs(timeout),
    };
    let work = folder.join("work");
    let small = shrink_finding(&oracles, require, &work, &key, &choices, budget);
    eprintln!(
        "{} decisions became {}.",
        choices.len(),
        small.choices.len()
    );
    let oracle = ["valid", "variant", "codegen", "crash", "run", "mistake"]
        .into_iter()
        .find(|o| key.starts_with(o))
        .unwrap_or("other");
    let f = Finding::new(oracle, key, command, String::new());
    if let Err(e) = write_finding(&oracles, &work, folder, &f, &small, &origin) {
        exit_with(&format!("cannot write the finding: {e}"));
    }
    let _ = std::fs::remove_dir_all(&work);
}

fn exit_with(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(2);
}
