"""Tests for classify_ci_changes.py: which CI mode a pull request gets from the files it changed.

    python3 -m unittest discover -s scripts/tools -p 'test_*.py'

Each test builds a small git repository in a temporary directory and runs the script in it, as CI
does. They need only python3 and git.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "classify_ci_changes.py"
CHECK_DOC_EXAMPLES = Path(__file__).resolve().parent / "check_doc_examples.py"

# A git that reads no configuration of the user who runs the tests.
GIT_ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}

PROSE = "# A page\n\nOnly prose.\n"
PARSED_EXAMPLE = '# A page\n\n```vx\nfn main() {\n    println("hi");\n}\n```\n'
RUN_EXAMPLE = (
    '# A page\n\n<!-- vx-doctest: run -->\n```vx\nfn main() {\n    println("hi");\n}\n```\n\n'
    "It prints:\n\n```text\nhi\n```\n"
)
RUN_EXAMPLE_WITHOUT_OUTPUT = (
    '# A page\n\n<!-- vx-doctest: run -->\n```vx\nfn main() {\n    println("hi");\n}\n```\n'
)
SKIPPED_AND_FRAGMENTS = (
    "# A page\n\n<!-- vx-doctest: skip -->\n```vx\nfn main() {}\n```\n\n"
    "```vx\nlet x = 1;\n```\n"
)
HTML_WITH_EXAMPLE = "<p>Look:</p>\n<pre><code>fn main() {\n}\n</code></pre>\n"
HTML_WITHOUT_EXAMPLE = "<p>Only prose.</p>\n"


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, env=GIT_ENV, capture_output=True, text=True, check=True
    ).stdout.strip()


def write(repo, files):
    """Write `files`, a dict of path to text. A text of None deletes the file."""
    for path, text in files.items():
        full = Path(repo) / path
        if text is None:
            full.unlink()
        else:
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text)


def commit(repo, files, message="change"):
    write(repo, files)
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def new_repo(directory, files):
    git(directory, "init", "--quiet", "-b", "main")
    commit(directory, {"README.md": PROSE, "src/main.rs": "fn main() {}\n", **files}, "base")


def run(repo, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=repo, env=GIT_ENV, capture_output=True
    )


class OnePullRequestCommit(unittest.TestCase):
    """The pull request is one commit on top of a base commit. The script compares the two."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def mode_after(self, changes, base_files=None):
        new_repo(self.repo, base_files or {})
        commit(self.repo, changes)
        result = run(self.repo, "--base", "HEAD~1")
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        return result.stdout.decode().strip()

    def example_files(self):
        return run(self.repo, "--base", "HEAD~1", "--doc-example-files")

    def test_prose_is_docs(self):
        self.assertEqual(self.mode_after({"docs/guide.md": PROSE, "README.md": PROSE + "More.\n"}), "docs")

    def test_skipped_examples_and_fragments_are_docs(self):
        self.assertEqual(self.mode_after({"docs/guide.md": SKIPPED_AND_FRAGMENTS}), "docs")

    def test_an_example_to_parse_is_docs_parse_and_names_its_file(self):
        self.assertEqual(self.mode_after({"docs/guide.md": PARSED_EXAMPLE}), "docs-parse")
        result = self.example_files()
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout, b"docs/guide.md\0")

    def test_an_example_to_run_is_docs_run(self):
        changes = {"docs/guide.md": RUN_EXAMPLE, "docs/other.md": PARSED_EXAMPLE}
        self.assertEqual(self.mode_after(changes), "docs-run")
        self.assertEqual(self.example_files().stdout, b"docs/guide.md\0docs/other.md\0")

    def test_a_run_example_without_its_output_fails(self):
        new_repo(self.repo, {})
        commit(self.repo, {"docs/guide.md": RUN_EXAMPLE_WITHOUT_OUTPUT})
        result = run(self.repo, "--base", "HEAD~1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"a `run` block needs a ```text block after it", result.stderr)

    def test_blog_pages_without_examples_are_docs(self):
        changes = {
            "www/blog/post.html": HTML_WITHOUT_EXAMPLE,
            "www/blog/index.html": HTML_WITHOUT_EXAMPLE,
            "www/blog/feed.xml": "<rss></rss>\n",
        }
        self.assertEqual(self.mode_after(changes), "docs")

    def test_web_pages_with_an_example_are_docs_parse(self):
        changes = {
            "www/blog/post.html": HTML_WITH_EXAMPLE,
            "www/manifesto/index.html": HTML_WITH_EXAMPLE,
        }
        self.assertEqual(self.mode_after(changes), "docs-parse")
        self.assertEqual(self.example_files().stdout, b"www/blog/post.html\0www/manifesto/index.html\0")

    def test_a_deleted_page_is_docs(self):
        mode = self.mode_after({"docs/old.md": None}, base_files={"docs/old.md": PARSED_EXAMPLE})
        self.assertEqual(mode, "docs")

    def test_code_moved_into_docs_is_full(self):
        code = "fn foo() {}\n" * 20
        new_repo(self.repo, {"src/foo.rs": code})
        commit(self.repo, {"src/foo.rs": None, "docs/foo.md": code})
        # git sees a rename, which `git diff` without --no-renames lists as docs/foo.md alone.
        self.assertEqual(git(self.repo, "diff", "--name-only", "HEAD~1", "HEAD"), "docs/foo.md")
        result = run(self.repo, "--base", "HEAD~1")
        self.assertEqual(result.stdout.decode().strip(), "full")

    def test_programs_and_scripts_under_docs_or_www_are_full(self):
        for path in ("www/install.sh", "docs/demo.vx", "docs/script.py"):
            with self.subTest(path=path):
                self.assertEqual(self.mode_after({path: "x\n"}), "full")
                self.tearDown()
                self.setUp()

    def test_site_file_types_outside_docs_and_www_are_full(self):
        # A test reads benchmarks/manifest.txt, so a .txt file there is not documentation.
        for path in ("benchmarks/manifest.txt", "stdlib/logo.svg"):
            with self.subTest(path=path):
                self.assertEqual(self.mode_after({path: "x\n"}), "full")
                self.tearDown()
                self.setUp()

    def test_markdown_in_tested_directories_is_full(self):
        # ci.yml greps every file under src/, and differential_pairs_hold.rs requires pair.env in
        # every subdirectory under utils/differential/pairs/.
        for path in (
            "src/bin/corpus/README.md",
            "utils/differential/pairs/new_pair/notes.md",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.mode_after({path: PROSE}), "full")
                self.tearDown()
                self.setUp()

    def test_docs_and_code_together_are_full(self):
        mode = self.mode_after({"docs/a.md": PROSE, "src/main.rs": "fn main() { }\n"})
        self.assertEqual(mode, "full")

    def test_workflows_and_scripts_are_full(self):
        for path in (".github/workflows/ci.yml", "scripts/tools/classify_ci_changes.py"):
            with self.subTest(path=path):
                self.assertEqual(self.mode_after({path: "x\n"}), "full")
                self.tearDown()
                self.setUp()

    def test_an_empty_change_is_full(self):
        self.assertEqual(self.mode_after({}), "full")

    def test_a_path_with_spaces_is_kept_whole(self):
        self.assertEqual(self.mode_after({"docs/my page.md": PARSED_EXAMPLE}), "docs-parse")
        self.assertEqual(self.example_files().stdout, b"docs/my page.md\0")

    def test_a_leading_dash_doc_path_is_not_dropped_by_check_doc_examples(self):
        self.assertEqual(
            self.mode_after({"--guide.md": PARSED_EXAMPLE, "docs/ok.md": PARSED_EXAMPLE}),
            "docs-parse",
        )
        result = self.example_files()
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout, b"./--guide.md\0docs/ok.md\0")
        paths = [p for p in result.stdout.decode().split("\0") if p]
        listed = subprocess.run(
            [sys.executable, str(CHECK_DOC_EXAMPLES), "--list", *paths],
            cwd=self.repo,
            env=GIT_ENV,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CHECK --guide.md:", listed.stdout)
        self.assertIn("CHECK docs/ok.md:", listed.stdout)

    def test_non_utf8_filename_falls_back_to_full(self):
        new_repo(self.repo, {})
        raw_path = os.fsencode(Path(self.repo) / "src") + b"/caf\xe9.rs"
        with open(raw_path, "wb") as fh:
            fh.write(b"fn x() {}\n")
        git(self.repo, "add", "--all")
        git(self.repo, "commit", "--quiet", "-m", "non-utf8 path")
        output = Path(self.repo) / "github_output"
        result = run(self.repo, "--base", "HEAD~1", "--github-output", str(output))
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout.decode().strip(), "full")
        self.assertEqual(output.read_text(), "mode=full\n")

    def test_doc_example_files_fails_when_there_are_none(self):
        self.mode_after({"docs/guide.md": PROSE})
        result = self.example_files()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"the mode is docs", result.stderr)

    def test_github_output_gets_the_mode(self):
        new_repo(self.repo, {})
        commit(self.repo, {"docs/guide.md": PARSED_EXAMPLE})
        output = Path(self.repo) / "github_output"
        output.write_text("other=1\n")
        result = run(self.repo, "--base", "HEAD~1", "--github-output", str(output))
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(output.read_text(), "other=1\nmode=docs-parse\n")


class MergeCommitOfAPullRequest(unittest.TestCase):
    """CI checks out the merge commit GitHub makes for a pull request, with main as its first
    parent and the pull request as its second. The script compares the merge commit with main."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.origin = Path(self.tmp.name) / "origin"
        self.checkout = Path(self.tmp.name) / "checkout"
        self.origin.mkdir()
        self.checkout.mkdir()
        new_repo(self.origin, {})

    def tearDown(self):
        self.tmp.cleanup()

    def make_pull_request(self, pr_changes, main_changes):
        """Branch a pull request, move main on, and store their merge commit as refs/pull/1/merge."""
        git(self.origin, "checkout", "--quiet", "-b", "pr")
        commit(self.origin, pr_changes, "pull request")
        git(self.origin, "checkout", "--quiet", "main")
        commit(self.origin, main_changes, "main moved on")
        git(self.origin, "merge", "--quiet", "--no-ff", "-m", "merge", "pr")
        git(self.origin, "update-ref", "refs/pull/1/merge", "HEAD")

    def fetch(self, depth):
        git(self.checkout, "init", "--quiet")
        git(self.checkout, "fetch", "--quiet", f"--depth={depth}", self.origin.as_uri(), "refs/pull/1/merge")
        git(self.checkout, "checkout", "--quiet", "FETCH_HEAD")

    def mode(self):
        result = run(self.checkout)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        return result.stdout.decode().strip()

    def test_only_the_pull_request_changes_count(self):
        # main changed code after the pull request branched. That change is not in the pull request.
        self.make_pull_request({"docs/a.md": PROSE}, {"src/main.rs": "fn main() { }\n"})
        self.fetch(depth=2)
        self.assertEqual(self.mode(), "docs")

    def test_code_in_the_pull_request_is_full(self):
        self.make_pull_request({"src/main.rs": "fn main() { }\n"}, {"docs/a.md": PROSE})
        self.fetch(depth=2)
        self.assertEqual(self.mode(), "full")

    def test_a_checkout_without_the_parents_is_full(self):
        self.make_pull_request({"docs/a.md": PROSE}, {"docs/b.md": PROSE})
        self.fetch(depth=1)
        self.assertEqual(self.mode(), "full")

    def test_a_commit_that_is_not_a_merge_is_full(self):
        commit(self.origin, {"docs/a.md": PROSE})
        self.assertEqual(run(self.origin).stdout.decode().strip(), "full")


if __name__ == "__main__":
    unittest.main()
