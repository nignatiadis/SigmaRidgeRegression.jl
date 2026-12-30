"""One pair of CSVs per array task, updated after each completed fit comparison."""
import csv
from collections import defaultdict


def read_groups(path):
    groups = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            groups[row.get("experiment", "pilot"), int(row["task"])].append(row)
    return groups


def save_group(path, key, rows):
    # Each task owns its files. Replace the small table atomically so that
    # an interrupted write leaves the previous settings intact.
    groups = read_groups(path) if path.exists() else {}
    groups[key] = rows
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for group in groups.values():
            writer.writerows(group)
    temporary.replace(path)
