---
name: commit-and-pr-messages
description: Write a commit message, a PR title or a PR description for Vx. Use before every commit, and before you open or edit a pull request.
---

# Commit messages, PR titles and PR descriptions

A reader of `git log` must understand a change in less than a minute. Most readers see only the
title. Some read the body. Almost no reader reads more than one screen.

## How a PR becomes a commit on `main`

The repository merges each PR as one squashed commit:

- Its title is the PR title, with ` (#1234)` at the end.
- Its body is the message of each commit on the branch, one after the other.

So each commit message on your branch goes to `main`, also the message of each review fix.

## The title

Write `area: what changed`, for example `check: a number with a suffix keeps its type as an argument`.

- **Area:** the part of Vx that the change is in, in lower case. Examples are `check`, `codegen`,
  `runtime`, `std::io`, `vx-format`, `book` and `ci`. `git log --oneline -- <path>` shows the area
  that earlier commits used.
- **What changed:** say what a user of Vx sees, or what the code does now. Do not say how the code
  does it.
- **Length:** a commit title has at most 72 characters. A PR title has at most 64, because GitHub
  adds ` (#1234)`.
- **One change:** if the title needs "and" to join two changes, make two commits or two PRs.
- **Plain words:** a CS undergrad must understand the title without the code. Do not use a name
  that only the change defines.
- Do not put an issue number, a file name or a period in the title.

| Do not write | Write |
| --- | --- |
| `std::io: Stdin::read_append, and a read of standard input that is ready does not wait for the poller` | Two PRs: `std::io: add Stdin::read_append`, and `std::io: a read of ready input does not wait for the poller` |
| `build: optimize the runtime in debug builds, so the tests of ifs in a row use the solver written in Vx` | `build: optimize the runtime in debug builds`. The reason goes in the body. |
| `tasks: test the looks of the deadlock watcher` | `tasks: test when the deadlock watcher reports` |
| `Fix #4645` | `check: a number with a suffix keeps its type as an argument` |

## The body

The body says why the change is necessary and what it does. Write it for a reader in a year, who
did not see the issue or the review.

1. The problem: what was wrong or missing. Use one to three sentences.
1. The change: what the code does now. Use one to three sentences.
1. If necessary, what a reader must know. Examples are a program that no longer compiles, or a
   limit that stays.
1. The trailers.

Write 5 to 10 lines, and wrap them at 72 columns. More than 15 lines tells you that a part of the
body belongs in a different place:

- What you ran, and what you broke to check a test, go in the PR description.
- A design discussion goes in the issue or in `docs/discussions/`. The body can name it.
- A table of benchmark numbers goes in the PR. The body gives the main number and the machine.

Do not put these in a commit message:

- a list of the files or functions that changed, because git shows them
- the steps of your work, or what you tried first
- sections such as "Validation:", "Testing:" or "Summary:"
- the review conversation, such as "as the reviewer asked"
- words that make no claim a reader can check, such as "properly" or "as expected"

An example:

```text
check: a number with a suffix keeps its type as an argument

A number literal that was an argument took the type of the parameter,
also when it had a suffix. So `show(5u64)` compiled for an `i8`
parameter. The parser now records the suffix, and only a literal with
no suffix takes the type of the parameter.

A program that gives `5u64` to an `i8` parameter no longer compiles.

Fixes: #4645
```

### Trailers

Put the trailers at the end, after an empty line:

- `Fixes: #N` when the commit fixes the issue. GitHub closes the issue when the PR merges.
- `Issue: #N` when the commit is a part of the issue, or relates to it.
- `Co-Authored-By: <tool> <address>` when an AI tool helped. The author of the commit is always
  the person.
- Do not add a link to an AI session, such as `Claude-Session: https://claude.ai/...`.

## Commits after the first one

A review fix, a merge of `main` and a CI fix are new commits. Do not amend a pushed commit, and do
not force-push. The message of each new commit also goes to `main`. So give it a title and at
most three lines, and do not repeat the `Fixes:` line:

```text
tasks: check each cycle of the deadlock report

One cycle of three tasks passed the old checks.
```

When a review changes what the PR does, also edit the PR title and description.

## The PR description

The PR title follows the rules of a commit title, with at most 64 characters.

The description is for the reviewer. It fits on one screen, about 40 lines. Use these parts, in
this order:

```markdown
Fixes #4645.

<The problem and the change, as in the commit body, in two to five sentences.>

## Testing

- <each new or changed test, and what it checks>
- <what you broke on purpose, and which check failed>
- <what you ran, and on which system. Say what you did not run.>

## Risk

- **Who notices:** <the programs, tools or platforms that behave differently>
- **Revert:** <a revert undoes all of it, or what a revert does not undo>
```

- Call the last part "Risk". Do not use names such as "Blast radius", "Merge danger" or
  "one-way door".
- When nothing behaves differently, write "**Who notices:** nobody. Only tests change."
- Put a long log or a full benchmark table in a PR comment, or in a `<details>` block.

## Before you commit

1. Write the message last, from the final diff. Do not write it from the history of your session.
1. Read the title alone. Does it say what changed, in 72 characters or less (64 for a PR)?
1. Read the body as a person who did not see your work. Does it have 15 lines or less?
1. Remove each sentence about how you tested or what you tried.
1. Check the wording with
   `python3 .claude/skills/asd-ste100/scripts/ste-lint.py <file with the message>`.
