#!/usr/bin/env python3
"""No-model tests for deterministic Stage 5.9 workload and CSV auditing."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from generate_stage_5_9_cache_stress_workload import (
    boundary_trace, category_targets, churn_trace, hotset_trace, workload_digest,
)
from summarize_stage_5_9_cache_stress import validate_request_indices


class StressHarnessTest(unittest.TestCase):
    def setUp(self):
        self.bases = [f"base_{index:02d}" for index in range(13)]
        self.partial_by_source = {
            base: [f"partial_{base}_75", f"partial_{base}_50", f"partial_{base}_25"]
            for base in self.bases
        }

    def test_hotset_trace_is_deterministic_and_has_200_requests(self):
        sources = {partial: base for base in self.bases[:5]
                   for partial in self.partial_by_source[base]}
        first = hotset_trace(self.bases, sources, "short_prefix")
        second = hotset_trace(self.bases, sources, "short_prefix")
        self.assertEqual(first, second)
        self.assertEqual(len(first), 200)
        self.assertEqual(sum(prefix == "short_prefix" for prefix, _ in first), 2)
        self.assertEqual(category_targets("hotset"),
                         {"full_hit": 120, "partial_hit": 50, "miss": 30})

    def test_churn_and_boundary_request_counts(self):
        churn = churn_trace(self.bases[:12], self.partial_by_source, "short_prefix")
        boundary = boundary_trace(self.bases[:8], self.partial_by_source, "short_prefix")
        self.assertEqual(len(churn), 300)
        self.assertEqual(len(boundary), 100)
        self.assertEqual(churn, churn_trace(self.bases[:12], self.partial_by_source, "short_prefix"))
        self.assertEqual(boundary, boundary_trace(self.bases[:8], self.partial_by_source, "short_prefix"))

    def test_workload_sha256_detects_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("alpha\n")
            (root / "b.txt").write_text("beta\n")
            first = workload_digest(root, ["a.txt", "b.txt"])
            second = workload_digest(root, ["b.txt", "a.txt"])
            self.assertEqual(first, second)
            self.assertEqual(len(first), hashlib.sha256().digest_size * 2)
            (root / "b.txt").write_text("changed\n")
            self.assertNotEqual(first, workload_digest(root, ["a.txt", "b.txt"]))

    def test_stress_csv_request_index_must_be_complete(self):
        rows = [{"request_id": str(index)} for index in range(1, 501)]
        self.assertTrue(validate_request_indices(rows, 500))
        rows[249]["request_id"] = "251"
        self.assertFalse(validate_request_indices(rows, 500))


if __name__ == "__main__":
    unittest.main()
