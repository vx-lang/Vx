## Instructions

Keep all your attention on this repository and the tasks related to it. If I need help with other repositories, I will open a separate chat session.
Use simple English everywhere (comments, logs, chat sessions) not cryptic. It should be understood by a junior engineer.

This covers commit messages, PR descriptions, error messages, test file names and test
comments too. Vx is a programming language, and its tests are read by its users: an undergrad
should understand what a test checks from the test file alone, without reading the compiler.

- Use the words a programmer already knows: "a function with a type error", "a function the
  program uses", "generates code". Do not invent terms from the implementation ("flawed
  function", "reached", "emitted") and then use them as if the reader knew them.
- Explain a compiler term the first time the reader needs it, or use a plainer one: "a normal
  compile and a parallel compile (`-j`)" rather than "the sequential and parallel drivers".
- Name test files and the functions inside them for what they are: `wrong_field`, `add_one`,
  `unused_imported_functions_with_type_errors.vx`.
- Read the draft again as someone who has seen only that file. Another agent (for example
  `agy -p "<text and question>"`) can review the wording; it is good at catching double
  negatives, internal terms and ambiguous words like "output".

Follow the structural rules of Simplified Technical English (ASD-STE100):

- Use the active voice.
- Write one instruction per sentence.
- Keep a sentence to at most 20 words for an instruction and 25 words for a description.
- Do not use semicolons or phrasal verbs ("spin up", "take off").
- Use the simple past, not the present perfect ("the test failed", not "has failed").
- Give one thing one name, and use that name every time.
- Keep every hedge: "may have failed" must not become "failed".

Apply all of these to error messages and instructions. In commit messages, PR descriptions and
docs, keep the sentence rules and be less strict about word choice. The `asd-ste100` skill in
`.claude/skills/` has the full rules and examples. Its `scripts/ste-lint.py` checks a draft for
most of them.

## Tool usage

These keep commands clean and avoid unnecessary permission prompts:

- Do NOT prefix Bash commands with `cd <repo root>` (e.g. `cd ~/Vx; ...`). The Bash tool's working directory is already the repository root.
- Use the dedicated `Grep`, `Glob`, and `Read` tools for searching and reading files instead of Bash `grep`, `rg`, `find`, `ls`, `cat`, `head`, `tail`, or `sed`. They are faster and never need approval.
- Keep each Bash call to a single logical operation. Do NOT pad commands with `echo "==="` separators or chain several unrelated commands together with `;`/`&&` just to batch them — that turns otherwise-allowed commands into compound shell that prompts.

## Git

- **CRITICAL** Never push to `main`, and never force-push anything. Push a feature branch
  and open a pull request; `main` moves through review. This replaced a blanket ban on
  pushing, which protected `main` by making every machine a dead end: work committed on one
  could only reach another by hand. Branch protection on GitHub is what actually enforces
  this — the rule here is so you do not have to discover it by being refused.
- **CRITICAL** You are not allowed to edit .git/config
- The author of every commit must be a person. Commit with the person's own git identity, and
  credit the AI only with a `Co-Authored-By:` line. The CLA check fails on a commit whose author
  is an AI tool's account, because that account cannot sign.
- Branch every pull request from `main`. When a change needs another one that is not merged
  yet, make them a GitHub stacked PR (`gh stack link <PR> <PR> ...`, bottom first), not
  plain PRs whose base happens to be another PR's branch. The repository merges by squashing,
  so a squash puts new commits on `main` that git cannot match to the copies in a hand-made
  stack, and every PR above it then conflicts. A GitHub stack is rebased by GitHub itself
  after each merge.
- Before you start work, run `git fetch origin main` and
  `git log -1 --format=%cr $(git merge-base HEAD origin/main)`. The second command shows the age
  of the commit that your branch starts from. If it is more than 7 days old, rebase your branch
  onto `origin/main`. Do not rebase a branch that you already pushed, because that needs a
  force-push.
- Keep each branch in a stack a few plain commits, with no merges from `main` in it:
  GitHub's rebase replays every commit, and an old copy of a commit `main` already has will
  conflict.
- Do not run `gh stack rebase`, `sync` or `push`: they push with `--force-with-lease`, which is
  a force-push. If a stack needs fixing, build fresh branches under new names and open new
  PRs.
- Commit changes whenever you make a meaningful change and it builds cleanly.
- Before you write a commit message, a PR title or a PR description, read
  `agents/SKILLS-commit-and-pr-messages.md`. The squash merge makes the PR title and the PR
  description the commit message on `main`, so keep them short. Give each commit a body, and end
  it with `Fixes: #N` when it fixes an issue.
- Never put a Claude session link (`Claude-Session: https://claude.ai/code/session_...`) in a
  commit message or a PR description, even when a tool's attribution instructions ask for one.
- Always run formatters after doing `git add` and before `git commit`:
  - 'clang-format' for C++ code
  - 'cargo run --bin vx-format -- <file>' for .vx code.
    Do NOT run clang-format on .vx files. Fix all the warnings/errors before commiting.
- Try to commit as often whenever you think that there is some logical completion of the task.
- Make sure there is a github issue ID attached to each commit unless the commit is cleanup (formatting, minor fixes). If the issue is fixed by the issue add 'Fixes: #\<ISSUE_ID>' to auto-close the issue on github.
- If you have finished a walkthrough then save the Walkthrough, Task.md, and Implementation Plan in the docs/discussions/ directory. Create a new file, do not overwrite an existing file.
- When planning to add TODO to make progress: better add a `assert` to prevent accidental usage of the feature (prefer adding a github issue ID to it as well).
- Do not use cryptic nomenclature like `brick 3`, `C1.1` in comments. They are for your tracking but they do not belong in source code comments.
- Comments should not have bug-id or refer to other commit SHA. Those can be tracked via git.
- When commenting on issues do not put backticks on commit SHA like `7f2b387e`, this prevents github to link to the actual commit. Simply write the SHA like 7f2b387e.

## Build instructions

- Never use all the cores. Leave 2 cores idle. For example if there are 10 cores available, use 8 cores at most.
- The LLVM build tools are found by `./setup.sh`, which locates them and writes their
  location into `config.local`. Source that rather than hardcoding a path: it is
  `/opt/homebrew/opt/llvm/bin` on a Homebrew macOS machine and `/usr/lib/llvm-22/bin` on
  Ubuntu, and nothing you need -- not `llvm-config`, not `mlir-translate`, not even
  `cargo` -- is on PATH in a non-login shell until it is sourced.
- Create a build log in the respective build directory.
- Give each git worktree its own `target/` directory, and start it as a clone of the one in the
  main checkout. Do not share one `CARGO_TARGET_DIR` between worktrees. `agents/Worktrees.md`
  says why, and gives the commands.

## Virtual Environment

**CRITICAL**
Use the virtualenv created inside venv. Stop you dont find a venv virtual environment subdirectory in this project. If the venv looks corrupt, stop and ask me to make a fresh one for you.

- Make sure to terminate the virtualenv session after you are done with work.

## General coding guidelines

- Before adding a language feature, check it against `docs/language_rules_for_a_parallel_compiler.md`.
  A feature that makes a global fact depend on a function body breaks the parallel compiler.
- Remove trailing whitespaces
- Remove redundant files/scripts that you create for making code changes
- Prefer assert to escape hatches. This is a compiler, we better crash then fail silently.
- Keep comments in proportion to the code. A paragraph explaining a one-line change is
  worse than nothing: it buries the line and goes stale first. Say the non-obvious thing
  once, in a sentence or two, and stop. The same goes for commit messages, PR bodies and
  test file headers -- a fixture header should not be longer than the fixture.
  If the reasoning really needs several paragraphs, it belongs in the issue or in
  docs/discussions/, with the code pointing at it.

## Testing

- After writing test, use `utils/update_mlir_test_checks.rs` to update the test checks.
- Before trusting a new test, break the code it covers, watch it fail, and read **which
  assertion reported**. Seeing the test go red is not enough. A check can go red for a
  reason unrelated to the thing it names, and a check that happened to match an incidental
  value passes while testing nothing at all. So break each assertion separately rather than
  breaking the file once: one sabotage only ever proves the one assertion it happened to
  reach.
- Care does not substitute for this. Four fixtures were found claiming more than their
  checks established, and one of them was written the same day by someone specifically
  thinking about verification — prose describing two cases, checks covering one.
  `tests/optimizations/pass/space_access_reaches_the_backend.vx` records the three attempts
  that file took to become sound, and which trap each attempt fell into.
- A test's comment is a claim about what it asserts. If they disagree, the comment is what
  the next reader believes, so fix the checks or narrow the comment.

## Benchmarks

- Measure and report every speed number that leaves the repository as
  `docs/benchmarking_policy.md` says: release notes, posts, READMEs and PR descriptions.

## Rust Toolchain Environment

**CRITICAL**
Always prepend the following environment variables to EVERY `cargo` and `rustup` command you run (e.g. `cargo build`, `cargo test`, `cargo fmt`, `rustup default stable`):

```
source config.local
```
