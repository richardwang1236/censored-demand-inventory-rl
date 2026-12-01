"""Regression tests for the temporal split and the paired cost interval."""

import csv
from datetime import date, timedelta
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiment_stats import paired_cost_gap


ROOT = Path(__file__).resolve().parents[1]


class ExperimentProtocolTest(unittest.TestCase):
    def test_2011_cancellation_does_not_revise_the_2010_archive(self):
        days = [date(2010, 1, 1) + timedelta(days=3 * i) for i in range(8)]
        days += [date(2010, 9, 1) + timedelta(days=i) for i in range(15)]
        past = [
            (i, "11111", "test item", 1 if day.month == 1 else 4, str(day), 1, 123)
            for i, day in enumerate(days, start=1)
        ]
        future = [
            ("C24", "11111", "test item", -1, "2011-01-02", 1, 123),
            ("25", "22222", "test-only item", 80, "2011-11-01", 1, 123),
        ]
        with TemporaryDirectory() as directory:
            work = Path(directory)
            for name, rows in (("past", past), ("combined", past + future)):
                source = work / f"{name}.csv"
                with source.open("w", newline="") as out:
                    writer = csv.writer(out)
                    writer.writerow(["Invoice", "StockCode", "Description", "Quantity",
                                     "InvoiceDate", "Price", "Customer ID"])
                    writer.writerows(rows)
                subprocess.run(
                    [sys.executable, str(ROOT / "real_data.py"), "--src", str(source),
                     "--out", str(work / name), "--strict-time-split"],
                    check=True, capture_output=True, text=True,
                )
            with np.load(work / "past" / "calibration" / "series.npz") as expected, \
                    np.load(work / "combined" / "calibration" / "series.npz") as actual:
                self.assertNotIn("D2011", actual.files)
                self.assertEqual(actual.files, expected.files)
                for key in expected.files:
                    np.testing.assert_array_equal(actual[key], expected[key])
                np.testing.assert_array_equal(actual["codes"], ["11111"])
                self.assertEqual(actual["D2010"][0, 0], 1)
            with np.load(work / "combined" / "series.npz") as replay:
                self.assertEqual(replay["D2011"].sum(), 0)

    def test_cost_bootstrap_samples_whole_skus(self):
        reference = np.array([10, 20, 80, 100])
        comparison = reference + 10
        # Each draw chooses two SKUs, each with two trajectories.
        draws = np.array([[0, 0], [1, 1], [0, 1]])
        stats = paired_cost_gap(reference, comparison, draws, runs_per_sku=2)
        self.assertAlmostEqual(stats["percent"], 100 * 10 / reference.mean())
        expected_draws = 100 * 10 / np.array([15, 90, reference.mean()])
        np.testing.assert_allclose(stats["ci95_percent"], np.quantile(expected_draws, [0.025, 0.975]))


if __name__ == "__main__":
    unittest.main()
