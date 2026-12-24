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
1. Publish the crates.io stubs `vxc` and `vxlang` at the new version. Each stub holds its name on
   crates.io and points at the toolchain. Run each command without `--publish` first. That is a
   dry run, and it uploads nothing. Do the dry run because crates.io never takes a version number
   twice, even after `cargo yank`.
   ```sh
   source config.local
   ./scripts/release/crates-io/publish.sh vxc 0.0.7
   ./scripts/release/crates-io/publish.sh vxlang 0.0.7
   ./scripts/release/crates-io/publish.sh vxc 0.0.7 --publish
   ./scripts/release/crates-io/publish.sh vxlang 0.0.7 --publish
   ```
   The script reads your crates.io token from `~/.cargo/credentials.toml`. If crates.io refuses
   the token, make a new one at https://crates.io/settings/tokens. Give it the `publish-update`
   scope for both crates. Then run `env -u CARGO_HOME cargo login` and paste the token. In a shell
   that sourced `config.local`, `CARGO_HOME` names the repository's `.cargo` folder. A plain
   `cargo login` then saves the token in that folder, and the script does not look there.
1. Update `llms.txt`. In `scripts/tools/gen_site_metadata.py`, set `RELEASE` to the new version.
   In `RELEASE_CHANGES`, list the changes that code written for an older Vx needs, with a link to
   the book page for each one. Open a PR. After the site deploys, check that
   https://vxlang.org/llms.txt names the new version.
