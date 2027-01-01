"""Tests for clean_actions_caches.py: which cache entries it deletes.

    python3 -m unittest discover -s scripts/tools -p 'test_*.py'

Each test gives the script a list of entries and a fixed time. No test calls the GitHub API.
"""

import unittest
from datetime import datetime, timezone
from unittest import mock

import clean_actions_caches as clean

NOW = datetime(2027, 1, 10, 12, 0, 0, tzinfo=timezone.utc)


def entry(ref: str, key: str, last_used: str) -> dict:
    return {
        "ref": ref,
        "key": key,
        "created_at": last_used,
        "last_accessed_at": last_used,
        "size_in_bytes": 1,
    }


def deleted(entries: list[dict], open_pull_requests: tuple[int, ...] = ()) -> list[str]:
    """Return the ref and key of each entry that the script deletes."""
    with mock.patch.object(clean, "is_open", lambda number: number in open_pull_requests):
        return [f"{e['ref']} {e['key']}" for e, _ in clean.entries_to_delete(entries, NOW)]


class TagEntries(unittest.TestCase):
    def test_a_tag_entry_that_no_run_used_for_2_days_and_1_hour_is_deleted(self):
        old = entry("refs/heads/refs/tags/v0.0.8", "llvm-abc", "2027-01-08T11:00:00.283198Z")
        self.assertEqual(deleted([old]), ["refs/heads/refs/tags/v0.0.8 llvm-abc"])

    def test_a_tag_entry_that_a_run_used_1_day_ago_is_kept(self):
        recent = entry("refs/heads/refs/tags/v0.0.9", "llvm-abc", "2027-01-09T12:00:00Z")
        self.assertEqual(deleted([recent]), [])

    def test_a_tag_ref_without_refs_heads_is_a_tag_too(self):
        old = entry("refs/tags/v0.0.8", "llvm-abc", "2027-01-01T00:00:00Z")
        self.assertEqual(deleted([old]), ["refs/tags/v0.0.8 llvm-abc"])

    def test_a_branch_entry_is_kept_however_old_it_is(self):
        main = entry("refs/heads/main", "llvm-ubuntu26-X64-abc", "2026-12-01T00:00:00Z")
        # A branch, not a tag, with a name that starts with "tags/".
        branch = entry("refs/heads/tags/old-work", "llvm-ubuntu26-X64-abc", "2026-12-01T00:00:00Z")
        self.assertEqual(deleted([main, branch]), [])


class PullRequestEntries(unittest.TestCase):
    def test_the_entries_of_a_closed_pull_request_are_deleted(self):
        closed = entry("refs/pull/7/merge", "llvm-ubuntu26-X64-abc", "2027-01-10T11:00:00Z")
        still_open = entry("refs/pull/8/merge", "llvm-ubuntu26-X64-abc", "2027-01-10T11:00:00Z")
        self.assertEqual(
            deleted([closed, still_open], open_pull_requests=(8,)),
            ["refs/pull/7/merge llvm-ubuntu26-X64-abc"],
        )


if __name__ == "__main__":
    unittest.main()
