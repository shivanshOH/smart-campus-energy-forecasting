import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/study_checksums.py"
spec = importlib.util.spec_from_file_location("study_checksums", SCRIPT)
study_checksums = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study_checksums)


def test_checksums_report_missing_changed_and_extra_files(tmp_path) -> None:
    folder = tmp_path / "study"
    folder.mkdir()
    for name in ("same", "changed", "missing"):
        (folder / name).write_text(name)
    record = tmp_path / "record.txt"
    found = study_checksums.checksums(folder)
    record.write_text("".join(f"{digest}  {name}\n" for name, digest in found.items()))
    assert study_checksums.compare(folder, record) == []
    (folder / "changed").write_text("different")
    (folder / "missing").unlink()
    (folder / "extra").write_text("extra")
    assert study_checksums.compare(folder, record) == [
        "missing: missing",
        "changed: changed",
        "not recorded: extra",
    ]
