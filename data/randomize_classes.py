#!/usr/bin/env python3
"""
Randomly reassigns class indices in YOLO-format label files (train/test/valid)
based on the number of classes (`nc`) declared in data.yaml.

Each line in a label .txt file is expected to look like:
    <class_index> <x_center> <y_center> <width> <height>

Only the class_index (first column) is replaced with a random integer in
[0, nc-1]; the bounding box coordinates are left untouched.

Usage:
    python randomize_classes.py [--dry-run] [--seed SEED]

Run from anywhere; paths are resolved relative to this script's location
(the `data` directory).
"""
import argparse
import random
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
YAML_PATH = DATA_DIR / "data.yaml"
SPLIT_DIRS = ["train", "test", "valid"]


def load_num_classes() -> int:
    text = YAML_PATH.read_text()
    match = re.search(r"^nc:\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise ValueError(f"Could not find 'nc: <int>' in {YAML_PATH}")
    nc = int(match.group(1))
    if nc < 1:
        raise ValueError(f"Invalid 'nc' in {YAML_PATH}: {nc}")
    return nc


def randomize_file(path: Path, nc: int, dry_run: bool) -> int:
    lines = path.read_text().splitlines()
    new_lines = []
    changed = 0
    for line in lines:
        parts = line.split()
        if not parts:
            new_lines.append(line)
            continue
        parts[0] = str(random.randint(0, nc - 1))
        new_lines.append(" ".join(parts))
        changed += 1

    if not dry_run:
        path.write_text("\n".join(new_lines) + ("\n" if lines else ""))

    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report what would change without writing any files.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Optional random seed for reproducibility.",
    )
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    nc = load_num_classes()
    print(f"Using nc={nc} from {YAML_PATH}")

    total_files = 0
    total_labels = 0
    for split in SPLIT_DIRS:
        split_dir = DATA_DIR / split
        if not split_dir.is_dir():
            print(f"Skipping missing directory: {split_dir}")
            continue

        txt_files = sorted(split_dir.glob("*.txt"))
        for txt_file in txt_files:
            n = randomize_file(txt_file, nc, args.dry_run)
            total_files += 1
            total_labels += n

        print(f"{split}: {len(txt_files)} label files")

    action = "Would update" if args.dry_run else "Updated"
    print(f"{action} {total_labels} object labels across {total_files} files.")


if __name__ == "__main__":
    main()
