"""Tests for classify_ci_changes.py: which CI mode a pull request gets from the files it changed.

    python3 -m unittest discover -s scripts/tools -p 'test_*.py'

Each test builds a small git repository in a temporary directory and runs the script in it, as CI
does. They need only python3 and git.
"""

import json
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


def parse_github_output(path):
    entries = {}
    for line in Path(path).read_text().splitlines():
        key, value = line.split("=", 1)
        entries[key] = value
    return entries


class OnePullRequestCommit(unittest.TestCase):
    """The pull request is one commit on top of a base commit. The script compares the two."""

    def classify_after(self, changes, base_files=None):
        """Run the classifier in a fresh temporary repository and return (mode, doc_example_files)."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            output = Path(tmp) / "github_output"
            new_repo(repo, base_files or {})
            commit(repo, changes)
            result = run(repo, "--base", "HEAD~1", "--github-output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            mode = result.stdout.decode().strip()
            outputs = parse_github_output(output)
            self.assertEqual(outputs["mode"], mode)
            return mode, json.loads(outputs["doc_example_files"])

    def test_prose_is_docs(self):
        mode, files = self.classify_after({"docs/guide.md": PROSE, "README.md": PROSE + "More.\n"})
        self.assertEqual((mode, files), ("docs", []))

    def test_skipped_examples_and_fragments_are_docs(self):
        mode, files = self.classify_after({"docs/guide.md": SKIPPED_AND_FRAGMENTS})
        self.assertEqual((mode, files), ("docs", []))

    def test_an_example_to_parse_is_docs_parse_and_names_its_file(self):
        mode, files = self.classify_after({"docs/guide.md": PARSED_EXAMPLE})
        self.assertEqual((mode, files), ("docs-parse", ["docs/guide.md"]))

    def test_an_example_to_run_is_docs_run(self):
        changes = {"docs/guide.md": RUN_EXAMPLE, "docs/other.md": PARSED_EXAMPLE}
        mode, files = self.classify_after(changes)
        self.assertEqual((mode, files), ("docs-run", ["docs/guide.md", "docs/other.md"]))

    def test_a_run_example_without_its_output_falls_back_to_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            output = Path(tmp) / "github_output"
            new_repo(repo, {})
            commit(repo, {"docs/guide.md": RUN_EXAMPLE_WITHOUT_OUTPUT})
            result = run(repo, "--base", "HEAD~1", "--github-output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout.decode().strip(), "full")
            self.assertIn(b"a `run` block needs a ```text block after it", result.stderr)
            outputs = parse_github_output(output)
            self.assertEqual(outputs["mode"], "full")
            self.assertEqual(json.loads(outputs["doc_example_files"]), [])

    def test_non_utf8_doc_contents_fall_back_to_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            new_repo(repo, {})
            (repo / "docs").mkdir()
            (repo / "docs/bad.md").write_bytes(b"# Bad\n\xff\xfe\n")
            git(repo, "add", "--all")
            git(repo, "commit", "--quiet", "-m", "bad utf8")
            result = run(repo, "--base", "HEAD~1")
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout.decode().strip(), "full")

    def test_blog_pages_without_examples_are_docs(self):
        changes = {
            "www/blog/post.html": HTML_WITHOUT_EXAMPLE,
            "www/blog/index.html": HTML_WITHOUT_EXAMPLE,
            "www/blog/feed.xml": "<rss></rss>\n",
        }
        mode, files = self.classify_after(changes)
        self.assertEqual((mode, files), ("docs", []))

    def test_web_pages_with_an_example_are_docs_parse(self):
        changes = {
            "www/blog/post.html": HTML_WITH_EXAMPLE,
            "www/manifesto/index.html": HTML_WITH_EXAMPLE,
        }
        mode, files = self.classify_after(changes)
        self.assertEqual((mode, files), ("docs-parse", ["www/blog/post.html", "www/manifesto/index.html"]))

    def test_a_deleted_page_is_docs(self):
        mode, files = self.classify_after({"docs/old.md": None}, base_files={"docs/old.md": PARSED_EXAMPLE})
        self.assertEqual((mode, files), ("docs", []))

    def test_code_moved_into_docs_is_full(self):
        code = "fn foo() {}\n" * 20
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            new_repo(repo, {"src/foo.rs": code})
            commit(repo, {"src/foo.rs": None, "docs/foo.md": code})
            # git sees a rename, which `git diff` without --no-renames lists as docs/foo.md alone.
            self.assertEqual(git(repo, "diff", "--name-only", "HEAD~1", "HEAD"), "docs/foo.md")
            result = run(repo, "--base", "HEAD~1")
            self.assertEqual(result.stdout.decode().strip(), "full")

    def test_programs_and_scripts_under_docs_or_www_are_full(self):
        for path in ("www/install.sh", "docs/demo.vx", "docs/script.py"):
            with self.subTest(path=path):
                mode, files = self.classify_after({path: "x\n"})
                self.assertEqual((mode, files), ("full", []))

    def test_site_file_types_outside_docs_and_www_are_full(self):
        # A test reads benchmarks/manifest.txt, so a .txt file there is not documentation.
        for path in ("benchmarks/manifest.txt", "stdlib/logo.svg"):
            with self.subTest(path=path):
                mode, files = self.classify_after({path: "x\n"})
                self.assertEqual((mode, files), ("full", []))

    def test_markdown_in_tested_directories_is_full(self):
        # ci.yml greps every file under src/, and differential_pairs_hold.rs requires pair.env in
        # every subdirectory under utils/differential/pairs/.
        for path in (
            "src/bin/corpus/README.md",
            "utils/differential/pairs/new_pair/notes.md",
        ):
            with self.subTest(path=path):
                mode, files = self.classify_after({path: PROSE})
                self.assertEqual((mode, files), ("full", []))

    def test_docs_and_code_together_are_full(self):
        mode, files = self.classify_after({"docs/a.md": PROSE, "src/main.rs": "fn main() { }\n"})
        self.assertEqual((mode, files), ("full", []))

    def test_workflows_and_scripts_are_full(self):
        for path in (".github/workflows/ci.yml", "scripts/tools/classify_ci_changes.py"):
            with self.subTest(path=path):
                mode, files = self.classify_after({path: "x\n"})
                self.assertEqual((mode, files), ("full", []))

    def test_an_empty_change_is_full(self):
        mode, files = self.classify_after({})
        self.assertEqual((mode, files), ("full", []))

    def test_a_path_with_spaces_is_kept_whole(self):
        mode, files = self.classify_after({"docs/my page.md": PARSED_EXAMPLE})
        self.assertEqual((mode, files), ("docs-parse", ["docs/my page.md"]))

    def test_special_doc_paths_survive_github_output_and_check_doc_examples(self):
        changes = {
            "--guide.md": PARSED_EXAMPLE,
            "-single.md": PARSED_EXAMPLE,
            "docs/my page.md": PARSED_EXAMPLE,
            "docs/line\nbreak.md": PARSED_EXAMPLE,
        }
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            output = Path(tmp) / "github_output"
            new_repo(repo, {})
            commit(repo, changes)
            result = run(repo, "--base", "HEAD~1", "--github-output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout.decode().strip(), "docs-parse")
            outputs = parse_github_output(output)
            paths = json.loads(outputs["doc_example_files"])
            self.assertEqual(
                paths,
                ["./--guide.md", "-single.md", "docs/line\nbreak.md", "docs/my page.md"],
            )
            listed = subprocess.run(
                [sys.executable, str(CHECK_DOC_EXAMPLES), "--list", *paths],
                cwd=repo,
                env=GIT_ENV,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("CHECK --guide.md:", listed.stdout)
            self.assertIn("CHECK -single.md:", listed.stdout)
            self.assertIn("CHECK docs/my page.md:", listed.stdout)
            self.assertIn("CHECK docs/line\nbreak.md:", listed.stdout)

    def test_non_utf8_filename_falls_back_to_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            output = Path(tmp) / "github_output"
            new_repo(repo, {})
            raw_path = os.fsencode(repo / "src") + b"/caf\xe9.rs"
            with open(raw_path, "wb") as fh:
                fh.write(b"fn x() {}\n")
            git(repo, "add", "--all")
            git(repo, "commit", "--quiet", "-m", "non-utf8 path")
            result = run(repo, "--base", "HEAD~1", "--github-output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout.decode().strip(), "full")
            outputs = parse_github_output(output)
            self.assertEqual(outputs["mode"], "full")
            self.assertEqual(json.loads(outputs["doc_example_files"]), [])

    def test_github_output_appends_mode_and_doc_example_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            output = Path(tmp) / "github_output"
            output.write_text("other=1\n")
            new_repo(repo, {})
            commit(repo, {"docs/guide.md": PARSED_EXAMPLE})
            result = run(repo, "--base", "HEAD~1", "--github-output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(
                output.read_text(),
                'other=1\nmode=docs-parse\ndoc_example_files=["docs/guide.md"]\n',
            )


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
