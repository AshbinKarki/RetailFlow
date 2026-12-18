"""Tiny synthetic workbook fixture; never confuse this with the UCI dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pandas as pd
from scripts.inspect_source import REQUIRED, profile


class SourceProfileTests(unittest.TestCase):
    def test_quality_observations(self):
        rows = [
            ["000001", "A", "Widget", 2, "2011-01-01 08:00", "3.50", "100", "UK"],
            ["000001", "A", "Widget", 2, "2011-01-01 08:00", "3.50", "100", "UK"],
            ["C000002", "A", "Widget", -1, "2011-01-02", "3.50", None, "UK"],
            ["000003", "B", None, "invalid", "bad-date", 0, None, "UK"],
        ]
        with TemporaryDirectory() as directory:
            file = Path(directory) / "synthetic.xlsx"
            pd.DataFrame(rows, columns=REQUIRED).to_excel(file, index=False)
            result = profile(file)
        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["identical_rows_beyond_first"], 1)
        self.assertEqual(result["unique_invoice_identifiers"], 3)
        self.assertEqual(result["cancellation_prefix_lines"], 1)
        self.assertEqual(result["negative_quantity_lines"], 1)
        self.assertEqual(result["nonpositive_unit_price_lines"], 1)
        self.assertEqual(result["invalid_nonmissing_quantities"], 1)
        self.assertEqual(result["invalid_nonmissing_dates"], 1)
        self.assertEqual(result["null_counts"]["CustomerID"], 2)

    def test_schema_validation(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "bad.xlsx"
            pd.DataFrame({"InvoiceNo": ["X"]}).to_excel(file, index=False)
            with self.assertRaisesRegex(ValueError, "Missing required columns"):
                profile(file)


if __name__ == "__main__":
    unittest.main()
