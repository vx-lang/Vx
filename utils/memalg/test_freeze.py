"""Tests for freeze.py: a harvested record does not depend on the folder that held the probe.

    python3 -m unittest discover -s utils/memalg -p 'test_*.py'

A fake compiler writes each record, so the tests need only python3. `freeze.py --verify` makes the
same comparison for every cell with the real compiler.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze  # noqa: E402

MACHINE = "fleet/h100-sxm.vx"
CELL_NAME = "probe_16384_SMEM.vx"


def harvest_rejected_cell(workdir, other_diagnostics=()):
    """Harvest one cell in `workdir` with a fake compiler that rejects it.

    The record has two errors about the probe, then `other_diagnostics`.
    """

    def fake_vxc(command, **_options):
        # Like vxc, name the probe by the path on the command line.
        probe = next(arg for arg in command if os.path.basename(arg) == CELL_NAME)
        record = {
            "file": probe,
            "machine": MACHINE,
            "verdict": "rejected",
            "diagnostics": [
                {"level": "error", "code": "E6009", "message": "tile too big", "file": probe},
                {"level": "error", "code": "E6010", "message": "tiles too big", "file": probe},
                *other_diagnostics,
            ],
        }
        json_path = command[command.index("--diagnostics-json") + 1]
        Path(json_path).write_text(json.dumps(record), encoding="utf-8")
        return subprocess.CompletedProcess(command, 1, "", "")

    with mock.patch("freeze.subprocess.run", fake_vxc):
        return freeze.harvest("vxc", MACHINE, 16384, "SMEM", workdir)


class HarvestRejectedCell(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workdir = folder.name

    def test_two_folders_give_the_same_record(self):
        with tempfile.TemporaryDirectory() as other_workdir:
            self.assertEqual(
                harvest_rejected_cell(self.workdir), harvest_rejected_cell(other_workdir)
            )

    def test_record_names_the_probe_without_its_folder(self):
        self.assertEqual(harvest_rejected_cell(self.workdir)["file"], CELL_NAME)

    def test_each_diagnostic_names_the_probe_without_its_folder(self):
        record = harvest_rejected_cell(self.workdir)
        self.assertEqual([d["file"] for d in record["diagnostics"]], [CELL_NAME, CELL_NAME])

    def test_diagnostic_about_another_file_keeps_its_path(self):
        # The second path ends in the name of the probe, but it is in another folder.
        for path in [MACHINE, f"other/{CELL_NAME}"]:
            with self.subTest(path=path):
                warning = {"level": "warning", "code": "W1028", "message": "", "file": path}
                record = harvest_rejected_cell(self.workdir, [warning])
                self.assertEqual(record["diagnostics"][2]["file"], path)

    def test_diagnostic_without_a_file_gets_none(self):
        # vxc leaves "file" out when a diagnostic is about the whole program.
        warning = {"level": "warning", "code": "W1028", "message": ""}
        record = harvest_rejected_cell(self.workdir, [warning])
        self.assertNotIn("file", record["diagnostics"][2])


if __name__ == "__main__":
    unittest.main()
