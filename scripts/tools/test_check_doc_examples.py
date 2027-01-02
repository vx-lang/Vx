"""Tests for check_doc_examples.py: parallel checks, the order of its report, and its options.

    python3 -m unittest discover -s scripts/tools -p 'test_*.py'

The tests run the script as a user would, with a fake vxc. They need only python3.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_doc_examples.py"

# A fake vxc. It reads comment lines in the example to know what to do:
#   // name: N                  the name it writes in the log
#   // wait-until-started: M    wait until the example named M started
#   // wait-until-finished: M   wait until the example named M finished
#   // hold: S                  sleep for S seconds while marked active
#   // alone                    fail if another fake vxc runs at the same time
#   // fail                     report an error that names the file it was given
# For a `run` example, it prints "hi". It writes the value of its `--package` option, or "-", to the
# file package-N.
FAKE_VXC = textwrap.dedent(
    """\
    import os, sys, time
    from pathlib import Path

    state = Path(os.environ["FAKE_VXC_STATE"])
    mode = "parse" if sys.argv[1] == "--parse-only" else "run"
    source = sys.argv[-1]
    marks = {}
    for line in Path(source).read_text().splitlines():
        if line.startswith("// "):
            key, _, value = line[3:].partition(":")
            marks[key.strip()] = value.strip()
    name = marks["name"]
    package = sys.argv[sys.argv.index("--package") + 1] if "--package" in sys.argv else "-"
    (state / f"package-{name}").write_text(package)

    def update_active(delta):
        lock = state / "active.lock"
        while True:
            try:
                os.mkdir(lock)
                break
            except FileExistsError:
                time.sleep(0.002)
        try:
            counts = state / "active.counts"
            if counts.exists():
                cur, peak = (int(x) for x in counts.read_text().split())
            else:
                cur, peak = 0, 0
            cur += delta
            peak = max(peak, cur)
            counts.write_text(f"{cur} {peak}\\n")
        finally:
            os.rmdir(lock)

    with open(state / "log", "a") as log:
        log.write(f"{mode} {name} {os.path.dirname(source)}\\n")
    update_active(1)
    try:
        (state / f"started-{name}").touch()

        def wait_for(path, what):
            deadline = time.monotonic() + 10
            while not path.exists():
                if time.monotonic() > deadline:
                    print(f"error: {name} waited for {what}, and it did not happen")
                    sys.exit(1)
                time.sleep(0.01)

        if "wait-until-started" in marks:
            peer = marks["wait-until-started"]
            wait_for(state / f"started-{peer}", f"{peer} to start")
        if "wait-until-finished" in marks:
            peer = marks["wait-until-finished"]
            wait_for(state / f"finished-{peer}", f"{peer} to finish")
        if "hold" in marks:
            time.sleep(float(marks["hold"]))
        if "alone" in marks:
            try:
                os.mkdir(state / "lock")
            except FileExistsError:
                print(f"error: {name} ran at the same time as another vxc")
                sys.exit(1)
            time.sleep(0.2)
            os.rmdir(state / "lock")

        (state / f"finished-{name}").touch()
        if "fail" in marks:
            print(f"error: {name} failed in {source}")
            sys.exit(1)
        if mode == "run":
            print("hi")
    finally:
        update_active(-1)
    """
)


def parsed_example(*marks):
    """A page whose only example is parsed. Its fence is on line 3."""
    comments = "".join(f"// {m}\n" for m in marks)
    return f"# A page\n\n```vx\n{comments}fn main() {{}}\n```\n"


def run_example(*marks):
    """A `run` example that must print "hi". Its fence is on line 1."""
    comments = "".join(f"// {m}\n" for m in marks)
    return f"<!-- vx-doctest: run -->\n```vx\n{comments}fn main() {{}}\n```\n\n```text\nhi\n```\n"


SKIPPED_ONLY = "<!-- vx-doctest: skip -->\n```vx\nfn main() {}\n```\n\n```vx\nlet x = 1;\n```\n"


class DocExamplesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pages = self.root / "pages"
        self.state = self.root / "state"
        self.tmpdir = self.root / "tmp"
        for d in (self.pages, self.state, self.tmpdir):
            d.mkdir()
        self.vxc = self.root / "vxc"
        self.vxc.write_text(f"#!{sys.executable}\n{FAKE_VXC}")
        self.vxc.chmod(0o755)

    def write_pages(self, pages):
        for name, text in pages.items():
            (self.pages / name).write_text(text)

    def check(self, *args, vxc=None):
        """Run check_doc_examples.py in the pages directory."""
        env = {
            **os.environ,
            "VXC": str(vxc or self.vxc),
            "FAKE_VXC_STATE": str(self.state),
            "TMPDIR": str(self.tmpdir),
        }
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=self.pages,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def vxc_log(self):
        """One (mode, name, directory of the file vxc got) tuple for each vxc call, in order."""
        log = self.state / "log"
        if not log.exists():
            return []
        return [tuple(line.split(" ", 2)) for line in log.read_text().splitlines()]

    def peak_active_vxc(self):
        """Largest number of fake vxc processes that ran at the same time."""
        counts = self.state / "active.counts"
        if not counts.exists():
            return 0
        return int(counts.read_text().split()[1])


def available_cpus():
    # Do not call check_doc_examples.default_jobs() here: if default_jobs() broke and returned 1,
    # the skipIf guard below would skip the default-parallelism test instead of failing it.
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


class Parallel(DocExamplesTest):
    def test_jobs_2_runs_two_vxc_at_the_same_time_and_no_more(self):
        # Each pair waits until its partner starts and holds briefly. A serial check fails, because
        # each example waits 10 seconds for its partner and then reports an error. Running more
        # than 2 at once pushes peak active above 2.
        self.write_pages(
            {
                "a.md": parsed_example("name: a", "wait-until-started: b", "hold: 0.15"),
                "b.md": parsed_example("name: b", "wait-until-started: a", "hold: 0.15"),
                "c.md": parsed_example("name: c", "wait-until-started: d", "hold: 0.15"),
                "d.md": parsed_example("name: d", "wait-until-started: c", "hold: 0.15"),
            }
        )
        result = self.check("--jobs", "2", "a.md", "b.md", "c.md", "d.md")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("4 documentation examples compiled, 0 skipped, 0 failed", result.stdout)
        self.assertEqual(self.peak_active_vxc(), 2)

    @unittest.skipIf(available_cpus() < 2, "machine has fewer than 2 available CPUs")
    def test_default_runs_in_parallel_when_multiple_cpus_are_available(self):
        self.write_pages(
            {
                "a.md": parsed_example("name: a", "wait-until-started: b"),
                "b.md": parsed_example("name: b", "wait-until-started: a"),
            }
        )
        result = self.check("a.md", "b.md")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("2 documentation examples compiled, 0 skipped, 0 failed", result.stdout)

    def test_jobs_1_runs_one_vxc_at_a_time(self):
        self.write_pages({f"{n}.md": parsed_example(f"name: {n}", "alone") for n in "abcd"})
        for jobs in (["--jobs", "1"], ["--jobs=1"], ["-j", "1"], ["-j1"]):
            with self.subTest(jobs=jobs):
                (self.state / "log").unlink(missing_ok=True)
                result = self.check(*jobs, "a.md", "b.md", "c.md", "d.md")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(len(self.vxc_log()), 4)

    def test_run_examples_start_before_parsed_examples(self):
        # a.md sorts first, but its example is only parsed.
        self.write_pages(
            {
                "a.md": parsed_example("name: parse-a"),
                "b.md": run_example("name: run-b1")
                + parsed_example("name: parse-b")
                + run_example("name: run-b2"),
            }
        )
        result = self.check("--jobs", "1", "a.md", "b.md")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            [(mode, name) for mode, name, _ in self.vxc_log()],
            [("run", "run-b1"), ("run", "run-b2"), ("parse", "parse-a"), ("parse", "parse-b")],
        )

    def test_failures_print_in_file_and_line_order_not_in_the_order_they_finish(self):
        # The `run` example in b.md starts first and fails first. The one in a.md fails after it.
        self.write_pages(
            {
                "a.md": parsed_example("name: slow", "wait-until-finished: fast", "fail"),
                "b.md": run_example("name: fast", "fail"),
            }
        )
        result = self.check("--jobs", "2", "a.md", "b.md")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stdout,
            "a.md:3: error: slow failed in a.md:3\n"
            "b.md:1: error: fast failed in b.md:1\n"
            "\n2 documentation examples compiled, 0 skipped, 2 failed\n",
        )
        self.assertIn("An example in the documentation no longer compiles.", result.stderr)

    def test_a_file_passed_twice_keeps_serial_failure_order(self):
        # Serial checks finish all examples in the first copy of a.md before the second copy.
        page = parsed_example("name: first", "fail") + run_example("name: second", "fail")
        self.write_pages({"a.md": page})
        result = self.check("--jobs", "2", "a.md", "a.md")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stdout,
            "a.md:3: error: first failed in a.md:3\n"
            "a.md:8: error: second failed in a.md:8\n"
            "a.md:3: error: first failed in a.md:3\n"
            "a.md:8: error: second failed in a.md:8\n"
            "\n4 documentation examples compiled, 0 skipped, 4 failed\n",
        )


class TemporaryFiles(DocExamplesTest):
    def assert_no_files_left_in_tmpdir(self):
        names = {d for _, _, d in self.vxc_log()}
        # Without this, an empty TMPDIR would prove nothing.
        self.assertEqual(names, {str(self.tmpdir)})
        self.assertEqual(list(self.tmpdir.iterdir()), [])

    def test_a_passing_check_removes_its_temporary_files(self):
        self.write_pages({"a.md": parsed_example("name: a") + run_example("name: b")})
        result = self.check("--jobs", "2", "a.md")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_no_files_left_in_tmpdir()

    def test_a_failing_check_removes_its_temporary_files(self):
        page = parsed_example("name: a", "fail") + run_example("name: b", "fail")
        self.write_pages({"a.md": page})
        result = self.check("--jobs", "2", "a.md")
        self.assertEqual(result.returncode, 1)
        self.assert_no_files_left_in_tmpdir()


class Packages(DocExamplesTest):
    def test_an_example_in_a_package_can_import_the_package(self):
        readme = self.pages / "packages" / "vx_demo" / "README.md"
        readme.parent.mkdir(parents=True)
        readme.write_text(run_example("name: in-package"))
        (self.pages / "packages" / "README.md").write_text(parsed_example("name: package-list"))
        self.write_pages({"guide.md": parsed_example("name: guide")})
        result = self.check("packages/vx_demo/README.md", "packages/README.md", "guide.md")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        expected = {"in-package": "vx_demo=packages/vx_demo", "package-list": "-", "guide": "-"}
        package = {name: (self.state / f"package-{name}").read_text() for name in expected}
        self.assertEqual(package, expected)


def as_doc_comment(markdown, indent=""):
    """The markdown as `///` lines. An empty line becomes a bare `///`."""
    return "".join(f"{indent}/// {line}".rstrip() + "\n" for line in markdown.splitlines())


class DocComments(DocExamplesTest):
    def test_a_failing_example_is_reported_at_its_line_in_the_vx_file(self):
        # The comment starts on line 2 and is indented, as on a method. Its fence is on line 4.
        comment = as_doc_comment(parsed_example("name: method", "fail"), indent="  ")
        self.write_pages({"list.vx": "impl List {\n" + comment + "  fn len() -> i32 {}\n}\n"})
        result = self.check("list.vx")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stdout,
            "list.vx:4: error: method failed in list.vx:4\n"
            "\n1 documentation examples compiled, 0 skipped, 1 failed\n",
        )

    def test_vxc_gets_the_example_without_the_slashes_and_with_its_indentation(self):
        page = "/// ```vx\n/// fn main() {\n///   f();\n///\n/// }\n/// ```\nfn f() {}\n"
        self.write_pages({"a.vx": page})
        copy = self.root / "copy"
        vxc = self.root / "copying-vxc"
        vxc.write_text(
            f"#!{sys.executable}\nimport shutil, sys\nshutil.copy(sys.argv[-1], {str(copy)!r})\n"
        )
        vxc.chmod(0o755)
        result = self.check("a.vx", vxc=vxc)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(copy.read_text(), "fn main() {\n  f();\n\n}\n")

    def test_skip_and_run_markers_work_in_a_doc_comment(self):
        self.write_pages(
            {"a.vx": as_doc_comment(SKIPPED_ONLY + "\n" + run_example("name: greet")) + "fn f() {}\n"}
        )
        result = self.check("a.vx")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 documentation examples compiled, 2 skipped, 0 failed", result.stdout)
        self.assertEqual([(mode, name) for mode, name, _ in self.vxc_log()], [("run", "greet")])

    def test_a_fence_with_no_end_does_not_hide_the_example_of_the_next_function(self):
        open_fence = as_doc_comment("```vx\nfn main() {}\n") + "fn f() {}\n\n"
        # The file ends inside the second comment, with no newline.
        last = as_doc_comment(parsed_example("name: next")).rstrip("\n")
        self.write_pages({"a.vx": open_fence + last})
        result = self.check("a.vx")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([name for _, name, _ in self.vxc_log()], ["next"])

    def test_code_and_ordinary_comments_are_not_examples(self):
        ordinary = as_doc_comment(parsed_example("name: ordinary")).replace("///", "//")
        self.write_pages({"a.vx": ordinary + "fn f() {}\n"})
        result = self.check("a.vx")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.vxc_log(), [])

    def test_with_no_files_given_only_the_vx_files_of_stdlib_are_checked(self):
        for name in ("stdlib/std/deep/a.vx", "stdlib/top.vx", "tests/b.vx"):
            path = self.pages / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(as_doc_comment(parsed_example(f"name: {path.stem}")) + "fn f() {}\n")
        self.write_pages({"guide.md": parsed_example("name: guide")})
        for command in (["init", "-q"], ["add", "."]):
            subprocess.run(["git", *command], cwd=self.pages, check=True)
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertCountEqual([name for _, name, _ in self.vxc_log()], ["a", "top", "guide"])


class CommandLine(DocExamplesTest):
    def test_a_bad_jobs_value_is_an_error_and_checks_nothing(self):
        self.write_pages({"a.md": parsed_example("name: a")})
        bad_cases = (
            ["--jobs", "0"],
            ["--jobs", "-1"],
            ["--jobs", "abc"],
            ["--jobs"],
            ["--jobs="],
            ["-j", "0"],
            ["-j", "-1"],
            ["-j", "abc"],
            ["-j"],
            ["-j0"],
            ["-j-1"],
        )
        for jobs in bad_cases:
            with self.subTest(jobs=jobs):
                result = self.check("a.md", *jobs)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--jobs", result.stderr)
                self.assertEqual(result.stdout, "")
        self.assertEqual(self.vxc_log(), [])

    def test_an_unknown_option_is_an_error(self):
        self.write_pages({"a.md": parsed_example("name: a")})
        result = self.check("--unknown", "a.md")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown option --unknown", result.stderr)
        self.assertEqual(self.vxc_log(), [])

    def test_help_describes_jobs(self):
        for flag in ("--help", "-h"):
            with self.subTest(flag=flag):
                result = self.check(flag)
                self.assertEqual(result.returncode, 0)
                self.assertIn("--jobs 4", result.stdout)
                self.assertIn("-j 4", result.stdout)

    def test_a_file_name_that_starts_with_two_dashes_comes_after_a_double_dash(self):
        self.write_pages({"--dashed.md": parsed_example("name: dashed")})
        result = self.check("--", "--dashed.md")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 documentation examples compiled", result.stdout)
        self.assertEqual([name for _, name, _ in self.vxc_log()], ["dashed"])

    def test_a_file_name_that_starts_with_one_dash_needs_no_double_dash(self):
        # classify_ci_changes.py passes such names as they are.
        self.write_pages(
            {
                "-single.md": parsed_example("name: single"),
                "-j.md": parsed_example("name: dash-j"),
                "-h.md": parsed_example("name: dash-h"),
            }
        )
        result = self.check("-single.md", "-j.md", "-h.md")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertCountEqual(
            [name for _, name, _ in self.vxc_log()],
            ["single", "dash-j", "dash-h"],
        )

    def test_list_works_without_vxc(self):
        self.write_pages({"a.md": parsed_example("name: a") + SKIPPED_ONLY})
        result = self.check("--list", "a.md", vxc=self.root / "missing")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            "  CHECK a.md:3\n"
            "  skip  a.md:7  (explicitly skipped)\n"
            "  skip  a.md:12  (fragment (no declaration))\n"
            "\n1 blocks would be checked, 2 skipped\n",
        )

    def test_a_page_with_only_skipped_examples_passes(self):
        self.write_pages({"a.md": SKIPPED_ONLY})
        result = self.check("--jobs", "4", "a.md")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            result.stdout, "\n0 documentation examples compiled, 2 skipped, 0 failed\n"
        )


if __name__ == "__main__":
    unittest.main()
