______________________________________________________________________

## name: commit-and-pr-messages description: Write a commit message, a PR title or a PR description for Vx. Use before every commit, and before you open or edit a pull request.

# Commit messages, PR titles and PR descriptions

A reader of `git log` must understand a change in less than a minute. Most readers see only the
title. Some read the body. Almost no reader reads more than one screen.

## Keep a PR small

A reviewer reads a small PR with care, and only skims a large one. A bug in a large PR is also
harder to find and to revert. So:

- Make each PR one change: one bug fix, one rule or one feature. A PR that makes the checker
  accept eight kinds of programs is eight PRs.
- Keep a PR to about 400 changed lines, with its tests. When a change cannot be smaller, say why
  in the description.
- Put a refactor that changes no behavior in its own PR, before the change that needs it. Then the
  reviewer checks only that nothing changed.
- Tests that record the current behavior can come first, in their own PR. Then each fix changes
  the expected results of its own tests only, and its diff shows what it changes.
- When a PR needs another one that is not merged yet, make a GitHub stack, as `agents/AGENTS.md`
  says.

## How a PR becomes a commit on `main`

The repository merges each PR as one squashed commit:

- Its title is the PR title, with ` (#1234)` at the end.
- Its body is the PR description.

So the PR description is the message that stays in `git log`. The messages of the commits on your
branch do not go to `main`, but the reviewer reads them.

## The title

Write `area: what changed`, for example `check: a number with a suffix keeps its type as an argument`.

- **Area:** the part of Vx that the change is in, in lower case. Examples are `check`, `codegen`,
  `runtime`, `std::io`, `vx-format`, `book` and `ci`. `git log --oneline -- <path>` shows the area
  that earlier commits used.
- **What changed:** say what a user of Vx sees, or what the code does now. Do not say how the code
  does it.
- **Length:** a PR title has at most 64 characters, because GitHub adds ` (#1234)`. A commit title
  has at most 72.
- **One change:** if the title needs "and" to join two changes, make two PRs.
- **Plain words:** a CS undergrad must understand the title without the code. Do not use a name
  that only the change defines.
- **Not the compiler's own words:** do not use a word for the compiler's data, such as `local`,
  `binder`, `slot`, `holder`, `flag` or the name of a field. Say "variable", "the ID of a
  variable" or "the `let` that declares it". A refactor says what the code finds, and how.
- **A bug fix names what the user saw:** the wrong error, the crash or the wrong output.
- Do not put an issue number, a file name or a period in the title.

| Do not write | Write |
| --- | --- |
| `std::io: Stdin::read_append, and a read of standard input that is ready does not wait for the poller` | Two PRs: `std::io: add Stdin::read_append`, and `std::io: a read of ready input does not wait for the poller` |
| `build: optimize the runtime in debug builds, so the tests of ifs in a row use the solver written in Vx` | `build: optimize the runtime in debug builds`. The reason goes in the description. |
| `tasks: test the looks of the deadlock watcher` | `tasks: test when the deadlock watcher reports` |
| `Fix #4645` | `check: a number with a suffix keeps its type as an argument` |
| `syntax: a call of a local holds the local` | `syntax: record which variable a closure call calls` |
| `check: a drop owner takes the local of its binder` | `check: drop checking takes a variable's ID from its let` |
| `check: the working set reads a tile's use by its local` | `check: no false E6010 for an unused tile that a later let hides` |

## Show the change with a snippet

A few lines of code are easier to read than a paragraph about them. In a PR description and in a
commit body, show the problem or the change with a short snippet:

- the lines of Vx that a user writes, and what they do before and after the change
- the error message or the output that changed
- the line of the compiler or of the library that changed, when that line is the whole idea

The snippet does not have to compile alone. Keep only the lines that matter, and write `...` for
the rest. Put the result in a comment on its line, as in `// now an error`. Keep a snippet to
about ten lines, and give its code block a language, as in ```` ```vx ````. Use a snippet in place
of a paragraph, not in addition to it.

## The PR description

The description is for the reviewer, and for a reader of `git log` in a year. That reader did not
see the issue or the review. Use these parts, in this order:

```markdown
<The problem: what was wrong or missing, in one to three sentences.>

<A snippet that shows the problem or the change.>

<The change: what the code does now, in one to three sentences. If necessary, add what a reader
must know, such as a program that no longer compiles.>

## Testing

- <each new or changed test, and what it checks>
- <what you broke on purpose, and which check failed>
- <what you ran, and on which system. Say what you did not run.>

## Risk

- **Who notices:** <the programs, tools or platforms that behave differently>
- **Revert:** <a revert undoes all of it, or what a revert does not undo>

Fixes: #4645
```

- Keep the description to 30 lines or less. Count a long paragraph as one line for each 100
  characters.
- Call the last part "Risk". Do not use names such as "Blast radius", "Merge danger" or
  "one-way door".
- When nothing behaves differently, write "**Who notices:** nobody. Only tests change."
- Put a long log, a benchmark table or a design discussion in a PR comment or in the issue. PR
  comments do not go to `main`. A `<details>` block in the description goes to `main` as text.
- When a review changes what the PR does, edit the title and the description. The merge uses them
  as they are at that time.

Do not put these in the description:

- a list of the files or functions that changed, because git shows them
- the steps of your work, or what you tried first
- the review conversation, such as "as the reviewer asked"
- words that make no claim a reader can check, such as "properly" or "as expected"

An example:

````markdown
A number literal that was an argument took the type of the parameter, also when it had a
suffix:

```vx
fn show(x : i8) -> void { ... }
show(5u64);    // compiled, and gave show an i8
```

The parser now records the suffix, and only a literal with no suffix takes the type of the
parameter. The call above is now an error.

## Testing

- A new test in `tests/frontend/fail/` checks the error for `show(5u64)`.
- I removed the suffix check, and the `CHECK:` line of the new test failed.
- `cargo test` passed on Linux x86_64. I did not run it on macOS.

## Risk

- **Who notices:** programs that give a number with a suffix to a parameter of another type.
- **Revert:** a revert undoes all of it.

Fixes: #4645
````

### Trailers

Put the trailers at the end of the description, after an empty line:

- `Fixes: #N` when the PR fixes the issue. GitHub closes the issue when the PR merges.
- `Issue: #N` when the PR is a part of the issue, or relates to it.
- `Co-Authored-By: <tool> <address>` when an AI tool helped, in each commit of your branch. The
  author of the commit is always the person. Do not put this line in the description. GitHub adds
  a `Co-authored-by:` line to the commit on `main` for each co-author of the commits of the
  branch, so a line in the description names the co-author twice. `gh pr create --fill` copies
  the line from the commit, so delete it there.
- Do not add a link to an AI session, such as `Claude-Session: https://claude.ai/...`.

## Commit messages on your branch

The reviewer reads the commits of a PR one by one, so keep their messages short:

- The first commit has a title, a body of 5 to 10 lines about the problem and the change, and the
  trailers. A snippet can be most of the body. Wrap the body at 72 columns. When a PR has one
  commit, `gh pr create --fill` uses its message as the description.
- A review fix, a merge of `main` and a CI fix are new commits. Give each one a title and at most
  three lines, and do not repeat the `Fixes:` line.
- Do not amend a pushed commit, and do not force-push.

## Before you ask for a review

1. Write the description last, from the final diff. Do not write it from the history of your
   session.
1. Read the title alone. Does it say what changed, in 64 characters or less, and in plain words?
1. Read the description as a person who did not see your work. Does it have 30 lines or less?
1. Find each paragraph that describes code. Can a snippet of a few lines replace it?
1. Move each log, table and step of your work to a PR comment.
1. Check the wording with
   `python3 .claude/skills/asd-ste100/scripts/ste-lint.py <file with the text>`.
