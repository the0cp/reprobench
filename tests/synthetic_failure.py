"""Run the failing baseline test that triggers the Actions investigation demo."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from synthetic_case import create_case


class MeasurementTest(unittest.TestCase):
    def test_measurement(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "input"
            create_case(directory)
            subprocess.run(["cc", "-std=c11", "-O0", "-Wall", "-Wextra", "baseline.c", "-o", "probe"],
                           cwd=directory, check=True)
            reading = subprocess.check_output(["./probe", "05"], cwd=directory, text=True)
            self.assertEqual(int(reading), 5, "input 05 should measure 5 counts")


if __name__ == "__main__":
    unittest.main()
