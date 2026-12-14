// The deadlock watcher in a program with a C `main` and no Vx `main`. It must report a real
// deadlock, and it must not stop a program that still works.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const REPORT: &str =
    "vx: deadlock: each task of the program waits, and nothing can wake one. The program stops.";

/// Each program here ends in about 2 seconds. A program that runs longer hangs.
const TIME_LIMIT: Duration = Duration::from_secs(60);

fn run(command: &mut Command, what: &str) -> Result<String, String> {
    let output = command
        .output()
        .map_err(|error| format!("could not run {what}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{what} failed ({}):\n{}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn runtime_library(vxc: &Path) -> Result<PathBuf, String> {
    let file = format!(
        "{}vx_std_core{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let dir = std::env::var_os("VX_RUNTIME_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| vxc.parent().unwrap().to_path_buf());
    let path = dir.join(&file);
    if path.exists() {
        Ok(path)
    } else {
        Err(format!(
            "{} is missing. Build it with cargo build.",
            path.display()
        ))
    }
}

/// Builds a program from `c_main` and, when given, the Vx library `vx_library`. Runs it, and
/// returns what it printed and its exit status. Fails when the program runs past `TIME_LIMIT`.
fn build_and_run(vx_library: Option<&str>, c_main: &str) -> Result<Output, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("create a test directory: {e}"))?;
    let dir = dir.path();
    let vxc = Path::new(env!("CARGO_BIN_EXE_vxc"));
    let clang = std::env::var("CLANG_PATH").unwrap_or_else(|_| "clang".to_string());
    let llvm_config =
        std::env::var("LLVM_CONFIG_PATH").unwrap_or_else(|_| "llvm-config".to_string());
    let libdir = run(Command::new(&llvm_config).arg("--libdir"), "llvm-config")?
        .trim()
        .to_string();
    let runtime = runtime_library(vxc)?;
    let suffix = std::env::consts::DLL_SUFFIX;
    let exe = dir.join("program");

    let c_file = dir.join("main.c");
    let c_obj = dir.join("main.o");
    std::fs::write(&c_file, c_main).map_err(|e| format!("write the C file: {e}"))?;
    run(
        Command::new(&clang)
            .arg("-c")
            .arg(&c_file)
            .arg("-o")
            .arg(&c_obj),
        "clang -c",
    )?;
    let mut link = Command::new(&clang);
    link.arg(&c_obj);
    if let Some(library) = vx_library {
        let source = dir.join("library.vx");
        let library_obj = dir.join("library.o");
        std::fs::write(&source, library).map_err(|e| format!("write the library: {e}"))?;
        run(
            Command::new(vxc)
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .arg(&source)
                .args(["--action", "emit-obj", "-o"])
                .arg(&library_obj),
            "vxc",
        )?;
        link.arg(&library_obj)
            .arg(format!("{libdir}/libmlir_c_runner_utils{suffix}"))
            .arg(format!("{libdir}/libmlir_runner_utils{suffix}"))
            .arg(format!("-Wl,-rpath,{libdir}"));
    }
    link.arg("-o")
        .arg(&exe)
        .arg(&runtime)
        .arg(format!(
            "-Wl,-rpath,{}",
            runtime.parent().unwrap().display()
        ))
        .arg("-lpthread")
        .arg("-lm");
    if cfg!(target_os = "linux") {
        link.arg("-Wl,--allow-shlib-undefined");
    }
    run(&mut link, "clang (link)")?;

    let mut child = Command::new(&exe)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not run the program: {e}"))?;
    let start = Instant::now();
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        if start.elapsed() > TIME_LIMIT {
            let _ = child.kill();
            return Err(format!("the program hung for {TIME_LIMIT:?}"));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    child.wait_with_output().map_err(|e| e.to_string())
}

fn printed(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

// A C `main` calls a Vx function. That function spawns a task and waits for its end. The task
// waits for ever on an atomic word that nothing sets. So the program must stop with a report.
#[test]
fn a_deadlock_in_a_vx_library_that_c_calls_is_reported() -> Result<(), String> {
    const LIBRARY: &str = r#"
import core::sync::atomic;
import std::sync::wait;

extern fn join_a_task_that_waits_for_ever() -> void {
  let word = AtomicI64::new(0);
  tasks {
    spawn {
      wait_while(&word, 0);
    };
  };
}
"#;
    const C_MAIN: &str = r#"
#include <stdio.h>
extern void join_a_task_that_waits_for_ever(void);
int main(void) {
  join_a_task_that_waits_for_ever();
  puts("the Vx function returned");
  return 0;
}
"#;
    let output = build_and_run(Some(LIBRARY), C_MAIN)
        .map_err(|e| format!("{e}. Expected a deadlock report."))?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    if output.status.success() || !stderr.lines().any(|l| l == REPORT) {
        return Err(format!(
            "expected the deadlock report and a failed exit. The program exited with {}, and \
             printed:\n{}",
            output.status,
            printed(&output)
        ));
    }
    Ok(())
}

// A thread that C started waits in the runtime, while the C `main` works for 1.5 seconds and
// then wakes it. The watcher does not count that thread, so it must not stop the program.
#[test]
fn a_c_thread_that_waits_while_the_c_main_works_is_not_a_deadlock() -> Result<(), String> {
    const C_MAIN: &str = r#"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
extern void vx_wait_while(const int64_t *word, int64_t value);
extern void vx_wake_all(const int64_t *word);
static volatile int64_t word = 0;
static void *foreign(void *a) {
  while (__atomic_load_n(&word, __ATOMIC_SEQ_CST) == 0) vx_wait_while((const int64_t *)&word, 0);
  return 0;
}
int main(void) {
  pthread_t t;
  pthread_create(&t, 0, foreign, 0);
  for (int i = 0; i < 15; i++) usleep(100000);
  __atomic_store_n(&word, 1, __ATOMIC_SEQ_CST);
  vx_wake_all((const int64_t *)&word);
  pthread_join(t, 0);
  puts("main finished");
  return 0;
}
"#;
    let output = build_and_run(None, C_MAIN)?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() || !stdout.lines().any(|l| l == "main finished") {
        return Err(format!(
            "expected `main finished` and exit status 0. The program exited with {}, and \
             printed:\n{}",
            output.status,
            printed(&output)
        ));
    }
    Ok(())
}
