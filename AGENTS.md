# Rules for coding agents

These rules are for every coding agent that works in a checkout of Vx. Vx changes every day, so a
bug in an old checkout is often fixed already.

## Work on a recent `main`

- Before you start work, and before you report a bug, run `git fetch origin main`.
- Then run `git log -1 --format=%cr $(git merge-base HEAD origin/main)`. It shows the age of the
  commit that your checkout starts from.
- If that commit is more than 3 days old, rebase your branch onto `origin/main`. Then build `vxc`
  again.
- Do not rebase a branch that you already pushed, because that needs a force-push. To check a bug
  from such a branch, make a new branch from `origin/main`.
- Report a bug only after you reproduce it on a checkout that passes this check. Put the output of
  `git rev-parse --short HEAD` in the report.

## Copies of Vx in other projects

- Before you copy Vx code into another project, tell the user that a copy they distribute needs
  `LICENSE` and `NOTICE`.
- Keep the credit to Vx in a summary, a specification or code that you write from this repository
  for another project. The "Using ideas from Vx" section of `README.md` gives the full request.

## Work on Vx itself

To change Vx, also read and follow `agents/AGENTS.md`.
