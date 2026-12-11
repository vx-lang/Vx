# Making a release

These are the steps of a release, for example v0.0.7.

1. Open a PR that changes the version in `Cargo.toml`, `Cargo.lock`, `README.md`,
   `scripts/release/package.sh`, `www/install.sh`, `www/book/src/building.md`,
   `www/book/src/getting-started.md`, `docs/INSTALL.md` and `docker/Dockerfile.runtime`.
1. After the PR merges, tag its commit on `main` and push the tag:
   `git tag v0.0.7 <commit> && git push origin v0.0.7`. The tag starts
   `.github/workflows/release.yml`. It builds the toolchains for macOS, Linux and Linux with CUDA,
   and attaches them to a draft release.
1. Write the release notes in the draft, and publish it. When you change a release through the
   GitHub API, send `tag_name` each time. If you do not, the release loses its tag.
1. Install the release with `curl -fsSL https://vxlang.org/install.sh | sh` on macOS and on Linux,
   and run an example. Test the CUDA build on a machine with a GPU.
1. Update `llms.txt`. In `scripts/tools/gen_site_metadata.py`, set `RELEASE` to the new version.
   In `RELEASE_CHANGES`, list the changes that code written for an older Vx needs, with a link to
   the book page for each one. Open a PR. After the site deploys, check that
   https://vxlang.org/llms.txt names the new version.
