//! Checks of the generator itself. They do not need vxc, except the last one.

use std::path::PathBuf;
use std::time::Duration;

use vx_gen::choices::Choices;
use vx_gen::features::{Feature, Features};
use vx_gen::gen::generate;
use vx_gen::oracle::Oracles;
use vx_gen::print::print;
use vx_gen::runner::case_seed;

/// The program of `seed`, or None when the generator gave up on it.
fn try_program(seed: u64, require: Features) -> Option<(String, Vec<u32>, Features)> {
    let mut c = Choices::random(seed);
    let (prog, features) = generate(&mut c, require)?;
    Some((print(&prog), c.used(), features))
}

/// The program of the first seed from `seed` on that the generator finishes.
fn program(seed: u64, require: Features) -> (String, Vec<u32>, Features) {
    (seed..)
        .find_map(|s| try_program(s, require))
        .expect("some seed gives a program")
}

fn all_features() -> Features {
    Features::parse(
        "structs,nested_structs,calls,field_of_call,if_expr,if_stmt,arith,compare,logic,\
         untyped_lets,mut_assign,refs,methods,borrow_clauses,options,vectors,tensors,\
         loops,break,early_return,mut_refs,raw_pointers",
    )
    .unwrap()
}

/// The generator's own checker accepts every program it makes, and every variant of it.
#[test]
fn every_program_and_variant_is_valid() {
    use vx_gen::validate::validate;
    use vx_gen::variants::Variant;
    let mut programs = 0;
    for (require, seeds) in [(Features::none(), 2000u64), (all_features(), 2000)] {
        for seed in 0..seeds {
            let Some((p, _)) = generate(&mut Choices::random(seed), require) else {
                continue;
            };
            if let Err(e) = validate(&p) {
                panic!("seed {seed}: {e}\n{}", print(&p));
            }
            for v in Variant::ALL {
                if let Some(changed) = v.apply(&p) {
                    if let Err(e) = validate(&changed) {
                        panic!(
                            "seed {seed}, variant {}: {e}\n{}",
                            v.name(),
                            print(&changed)
                        );
                    }
                }
            }
            programs += 1;
        }
    }
    assert!(programs > 3800, "only {programs} programs were made");
}

/// Programs made around a known program are valid, and most of them differ from it.
#[test]
fn programs_around_a_known_program_are_valid() {
    use vx_gen::validate::validate;
    let (known, choices, _) = program(case_seed(7, 3), all_features());
    let mut different = 0;
    let mut made = 0;
    for seed in 0..500 {
        let Some((p, _)) = generate(&mut Choices::mutated(&choices, seed), all_features()) else {
            continue;
        };
        if let Err(e) = validate(&p) {
            panic!("seed {seed}: {e}\n{}", print(&p));
        }
        made += 1;
        different += (print(&p) != known) as usize;
    }
    assert!(made > 400, "only {made} of 500 cases made a program");
    assert!(
        different > made / 2,
        "only {different} of {made} programs differ from the known one"
    );
}

/// Each inserted mistake breaks the rule that it is meant to break, by vx-gen's own checker.
#[test]
fn each_mistake_breaks_its_rule() {
    use vx_gen::mistakes::Mistake;
    use vx_gen::validate::validate;
    let expected = |m: Mistake| match m {
        Mistake::UseAfterMove => "used after it moved",
        Mistake::MoveWhileBorrowedByCall | Mistake::MoveWhileBorrowedByMethod => "moves after",
        Mistake::FalseClause => "says `!reaches",
        Mistake::EscapeOfALocal => "into its local",
    };
    let mut applied = [0usize; 5];
    for seed in 0..3000u64 {
        let Some((p, _)) = generate(&mut Choices::random(seed), all_features()) else {
            continue;
        };
        for (n, m) in Mistake::ALL.into_iter().enumerate() {
            let Some(wrong) = m.apply(&p) else {
                continue;
            };
            applied[n] += 1;
            match validate(&wrong) {
                Ok(()) => panic!("seed {seed}: {} broke no rule\n{}", m.name(), print(&wrong)),
                Err(e) => assert!(
                    e.contains(expected(m)),
                    "seed {seed}: {} broke another rule: {e}\n{}",
                    m.name(),
                    print(&wrong)
                ),
            }
        }
    }
    for (n, m) in Mistake::ALL.into_iter().enumerate() {
        assert!(
            applied[n] >= 15,
            "{} applied to only {} programs",
            m.name(),
            applied[n]
        );
    }
}

#[test]
fn the_generator_rarely_gives_up() {
    let all = Features::parse(
        "structs,nested_structs,calls,field_of_call,refs,methods,borrow_clauses,options,vectors,tensors,\
         loops,break,early_return,mut_refs,raw_pointers",
    )
    .unwrap();
    let gave_up = (0..1000)
        .filter(|i| try_program(case_seed(6, *i), all).is_none())
        .count();
    assert!(
        gave_up < 50,
        "the generator gave up on {gave_up} of 1000 cases"
    );
}

#[test]
fn the_same_seed_gives_the_same_program() {
    for i in 0..50 {
        let seed = case_seed(1, i);
        assert_eq!(
            program(seed, Features::none()).0,
            program(seed, Features::none()).0
        );
    }
}

#[test]
fn replaying_the_used_decisions_gives_the_same_program() {
    for i in 0..300 {
        let (src, used, _) = program(case_seed(2, i), Features::none());
        let mut c = Choices::replay(&used);
        let (prog, _) = generate(&mut c, Features::none()).unwrap();
        assert_eq!(print(&prog), src, "case {i}");
    }
}

#[test]
fn empty_decisions_give_the_smallest_program() {
    let mut c = Choices::replay(&[]);
    let (prog, features) = generate(&mut c, Features::none()).unwrap();
    assert_eq!(features, Features::none());
    let expected = "\
fn mix(h: i64, x: i64) -> i64 {
    return ((h * 31i64) + x) % 1000003i64;
}

fn main() -> i32 {
    let mut h: i64 = 0i64;
    print(h);
    return 0i32;
}
";
    assert_eq!(print(&prog), expected);
}

#[test]
fn a_required_feature_is_on_in_every_program() {
    let require = Features::parse("field_of_call").unwrap();
    for i in 0..100 {
        let (_, _, features) = program(case_seed(3, i), require);
        assert!(features.has(Feature::FieldOfCall), "case {i}");
    }
}

#[test]
fn field_of_call_programs_contain_a_field_of_a_call() {
    // The feature only allows the shape, so not every program has it. Most of them should.
    let require = Features::parse("field_of_call").unwrap();
    let with_shape = (0..200)
        .filter(|i| {
            let (src, _, _) = program(case_seed(4, *i), require);
            src.contains(").x")
        })
        .count();
    assert!(
        with_shape > 20,
        "only {with_shape} of 200 programs had a field of a call"
    );
}

/// Runs the oracles on a few programs. vxc has open bugs that vx-gen finds, so this checks only
/// that nothing crashes and that vx-gen made no program that breaks its own rules.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn a_few_programs_pass_the_oracles() {
    let vxc = std::env::var_os("VX_GEN_VXC")
        .expect("this test runs vxc: set VX_GEN_VXC to the path of a vxc");
    let oracles = Oracles {
        vxc: PathBuf::from(vxc),
        codegen: true,
        timeout: Duration::from_secs(60),
    };
    let work = std::env::temp_dir().join(format!("vx-gen-smoke-{}", std::process::id()));
    let mut failures = Vec::new();
    for i in 0..20 {
        let (src, _, _) = program(case_seed(5, i), Features::none());
        if let Some(f) = oracles.check(&src, &work).finding {
            if f.oracle == "crash" || f.oracle == "vx-gen" {
                failures.push(format!("case {i}: {}\n{src}", f.key));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&work);
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
