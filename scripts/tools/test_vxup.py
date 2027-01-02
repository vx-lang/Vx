"""Tests for vxup, the toolchain manager in www/install.sh.

    python3 -m unittest discover -s scripts/tools -p 'test_*.py'

Each test makes a VX_HOME with fake toolchains, whose tools print their name and version. No test
downloads anything, so `vxup install` is not tested here.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

INSTALL_SH = Path(__file__).resolve().parents[2] / "www" / "install.sh"


class VxHome:
    """A VX_HOME in a temporary folder, and a copy of install.sh under the name vxup."""

    def __init__(self, root: Path):
        self.home = root / "home"
        self.vxup = root / "bin" / "vxup"
        self.vxup.parent.mkdir(parents=True)
        self.vxup.write_bytes(INSTALL_SH.read_bytes())

    def add_toolchain(self, version: str, tools: tuple[str, ...] = ("vxc", "vx-format")) -> None:
        bin_dir = self.home / "toolchains" / version / "bin"
        bin_dir.mkdir(parents=True)
        for tool in tools:
            path = bin_dir / tool
            path.write_text(f"#!/bin/sh\necho {tool} {version}\n")
            path.chmod(0o755)

    def vxup_run(self, *args: str) -> subprocess.CompletedProcess:
        env = dict(os.environ, VX_HOME=str(self.home), NO_COLOR="1")
        return subprocess.run(["sh", str(self.vxup), *args], env=env, capture_output=True, text=True)

    def tool_output(self, name: str) -> str:
        """What the tool `name` in VX_HOME/bin prints."""
        path = self.home / "bin" / name
        return subprocess.run([str(path)], capture_output=True, text=True, check=True).stdout.strip()

    def bin_names(self) -> list[str]:
        return sorted(path.name for path in (self.home / "bin").iterdir())


class VxupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.vx = VxHome(Path(tmp.name))

    def passes(self, *args: str) -> str:
        """Run vxup, check that it exits with 0, and return what it prints."""
        result = self.vx.vxup_run(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def fails(self, *args: str) -> str:
        """Run vxup, check that it exits with an error, and return its error message."""
        result = self.vx.vxup_run(*args)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        return result.stderr


class List(VxupTest):
    def test_list_sorts_by_version_number_and_marks_the_default(self):
        for version in ("v0.0.9", "v0.0.10", "v0.0.5"):
            self.vx.add_toolchain(version)
        self.passes("default", "v0.0.9")
        self.assertEqual(
            self.passes("list").splitlines(), ["v0.0.5", "v0.0.9 (default)", "v0.0.10"]
        )

    def test_list_with_no_toolchain_says_how_to_install_one(self):
        self.assertIn("vxup install", self.passes("list"))


class Default(VxupTest):
    def test_default_changes_which_vxc_runs(self):
        self.vx.add_toolchain("v0.0.7")
        self.vx.add_toolchain("v0.0.8")
        self.passes("default", "v0.0.7")
        self.assertEqual(self.vx.tool_output("vxc"), "vxc v0.0.7")
        self.passes("default", "v0.0.8")
        self.assertEqual(self.vx.tool_output("vxc"), "vxc v0.0.8")
        self.assertEqual(self.passes("default").strip(), "v0.0.8")

    def test_default_takes_a_version_without_the_v(self):
        self.vx.add_toolchain("v0.0.8")
        self.passes("default", "0.0.8")
        self.assertEqual(self.passes("default").strip(), "v0.0.8")

    def test_vx_home_bin_has_a_link_for_each_tool_of_the_default_and_no_other(self):
        self.vx.add_toolchain("v0.0.7", tools=("vxc",))
        self.vx.add_toolchain("v0.0.8", tools=("vxc", "vx-api"))
        self.passes("default", "v0.0.8")
        self.assertEqual(self.vx.bin_names(), ["vx-api", "vxc"])
        self.passes("default", "v0.0.7")
        self.assertEqual(self.vx.bin_names(), ["vxc"])

    def test_a_toolchain_tool_named_vxup_does_not_replace_vxup(self):
        self.vx.add_toolchain("v0.0.8", tools=("vxc", "vxup"))
        vxup = self.vx.home / "bin" / "vxup"
        vxup.parent.mkdir(parents=True)
        vxup.write_text("the vxup copy\n")
        self.passes("default", "v0.0.8")
        self.assertFalse(vxup.is_symlink())
        self.assertEqual(vxup.read_text(), "the vxup copy\n")

    def test_default_of_a_version_that_is_not_installed_keeps_the_old_default(self):
        self.vx.add_toolchain("v0.0.8")
        self.passes("default", "v0.0.8")
        self.assertIn("vxup install v0.0.9", self.fails("default", "v0.0.9"))
        self.assertEqual(self.vx.tool_output("vxc"), "vxc v0.0.8")


class Uninstall(VxupTest):
    def test_uninstall_deletes_a_toolchain_that_is_not_the_default(self):
        self.vx.add_toolchain("v0.0.7")
        self.vx.add_toolchain("v0.0.8")
        self.passes("default", "v0.0.8")
        self.passes("uninstall", "v0.0.7")
        self.assertFalse((self.vx.home / "toolchains" / "v0.0.7").exists())
        self.assertEqual(self.passes("list").splitlines(), ["v0.0.8 (default)"])

    def test_uninstall_does_not_delete_the_default(self):
        self.vx.add_toolchain("v0.0.8")
        self.passes("default", "v0.0.8")
        self.assertIn("v0.0.8 is the default toolchain", self.fails("uninstall", "v0.0.8"))
        self.assertEqual(self.vx.tool_output("vxc"), "vxc v0.0.8")

    def test_uninstall_does_not_delete_a_folder_outside_the_toolchains(self):
        self.vx.add_toolchain("v0.0.8")
        other = self.vx.home / "other"
        other.mkdir()
        for name in ("../other", ".", ".."):
            with self.subTest(name=name):
                self.assertIn("is not a Vx version", self.fails("uninstall", name))
        self.assertTrue(other.exists())


class Commands(VxupTest):
    def test_a_command_that_vxup_does_not_have_is_an_error(self):
        self.assertIn("vxup has no command 'frob'", self.fails("frob"))

    def test_vxup_with_no_command_shows_the_help(self):
        self.assertIn("vxup list", self.passes())


if __name__ == "__main__":
    unittest.main()
