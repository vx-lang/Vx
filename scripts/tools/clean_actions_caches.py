#!/usr/bin/env python3
"""Delete the GitHub Actions cache entries that no run can use again.

An entry belongs to the branch or the pull request whose run saved it. Every pull request can
use an entry of a branch, such as main, so this script keeps those. It deletes:

- each entry of a closed or merged pull request.
- an entry of an open pull request when the same pull request has a newer entry, and the two
  keys differ only in the content hash at their end. A run restores an exact key, or else the
  newest entry with a matching prefix, so no run restores the older entry.
- an entry of a release tag that no run used for 2 days. Only a run of the same tag can restore
  it, such as a re-run of a failed release job.

Without --delete, it only prints what it would delete. It needs `gh`, logged in, or GH_TOKEN
and GH_REPO in CI.

    python3 scripts/tools/clean_actions_caches.py [--delete]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

# A key that ends in a content hash, such as `vxlc-lean-<sha256 of the files>`.
KEY_WITH_HASH = re.compile(r"^(?P<stem>.+)-[0-9a-f]{16,}$")
PULL_REQUEST_REF = re.compile(r"^refs/pull/(?P<number>\d+)/")
# GitHub lists the entries of a tag run as `refs/heads/refs/tags/<tag>`.
TAG_REF = re.compile(r"^(refs/heads/)?refs/tags/")
TAG_DAYS = 2


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def list_entries() -> list[dict]:
    out = gh(
        "api",
        "--paginate",
        "repos/{owner}/{repo}/actions/caches?per_page=100",
        "--jq",
        ".actions_caches[]",
    )
    return [json.loads(line) for line in out.splitlines() if line]


def is_open(number: int) -> bool:
    return json.loads(gh("api", f"repos/{{owner}}/{{repo}}/pulls/{number}"))["state"] == "open"


def last_used(entry: dict) -> datetime:
    # Such as 2026-12-31T17:33:17.283198Z. The seconds are enough.
    return datetime.strptime(entry["last_accessed_at"][:19], "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=timezone.utc
    )


def entries_to_delete(entries: list[dict], now: datetime) -> list[tuple[dict, str]]:
    """Return each entry that no run can use, with the reason."""
    by_pull_request: dict[int, list[dict]] = {}
    found = []
    for entry in entries:
        ref = PULL_REQUEST_REF.match(entry["ref"])
        if ref:
            by_pull_request.setdefault(int(ref["number"]), []).append(entry)
        elif TAG_REF.match(entry["ref"]) and now - last_used(entry) > timedelta(days=TAG_DAYS):
            found.append((entry, f"no run used it for {TAG_DAYS} days"))

    for number, own in sorted(by_pull_request.items()):
        if not is_open(number):
            found += [(entry, f"#{number} is closed") for entry in own]
            continue
        newest: dict[str, dict] = {}
        for entry in sorted(own, key=lambda e: e["created_at"]):
            key = KEY_WITH_HASH.match(entry["key"])
            if not key:
                continue
            older = newest.get(key["stem"])
            if older:
                found.append((older, f"#{number} has a newer {key['stem']}-<hash>"))
            newest[key["stem"]] = entry
    return found


def gigabytes(entries: list[dict]) -> str:
    return f"{sum(e['size_in_bytes'] for e in entries) / 2**30:.2f} GB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delete", action="store_true", help="delete; without it, only print")
    args = parser.parse_args()

    entries = list_entries()
    found = entries_to_delete(entries, datetime.now(timezone.utc))
    print(f"{len(entries)} entries, {gigabytes(entries)}.")
    for entry, reason in found:
        size = entry["size_in_bytes"] // 2**20
        print(f"  {size:5} MB  {entry['ref']}  {entry['key'][:60]}  ({reason})")
    verb = "Deleting" if args.delete else "Would delete"
    print(f"{verb} {len(found)} entries, {gigabytes([e for e, _ in found])}.")
    if args.delete:
        for entry, _ in found:
            gh("api", "-X", "DELETE", f"repos/{{owner}}/{{repo}}/actions/caches/{entry['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
