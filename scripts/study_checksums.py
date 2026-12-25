"""Record or verify SHA-256 checksums of the saved study files.

    python scripts/study_checksums.py          # verify against the recorded list
    python scripts/study_checksums.py --write  # record the list

The files stay out of Git. The list is in Git, so a copy can be proved unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts/study/896f681a9a8cb146"
RECORD = ROOT / "docs/evidence/study/file-checksums.txt"


def checksums(folder: Path) -> dict[str, str]:
    result = {}
    for path in sorted(item for item in folder.rglob("*") if item.is_file()):
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        result[path.relative_to(folder).as_posix()] = digest
    return result


def compare(folder: Path, record: Path) -> list[str]:
    """Return one line per missing, changed or unrecorded file."""
    lines = record.read_text(encoding="utf-8").splitlines()
    expected = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
    if not (folder / "tables").is_dir():  # large and rebuildable, so a backup may omit them
        expected = {k: v for k, v in expected.items() if not k.startswith("tables/")}
    found = checksums(folder)
    return (
        [f"missing: {name}" for name in expected if name not in found]
        + [
            f"changed: {name}"
            for name in expected
            if found.get(name, expected[name]) != expected[name]
        ]
        + [f"not recorded: {name}" for name in found if name not in expected]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=STUDY, help="study folder or a copy of it")
    parser.add_argument("--write", action="store_true", help="record instead of verify")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"folder not found: {args.folder}")
    if args.write:
        found = checksums(args.folder)
        text = "".join(f"{digest}  {name}\n" for name, digest in found.items())
        RECORD.write_text(text, encoding="utf-8", newline="\n")
        print(f"Recorded {len(found)} files in {RECORD.relative_to(ROOT)}")
        return 0
    problems = compare(args.folder, RECORD)
    if not (args.folder / "tables").is_dir():
        print("The rebuildable tables folder is absent, so it was not checked.")
    print("\n".join(problems) if problems else "All study files match the recorded checksums.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
