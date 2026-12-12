import pytest
import yaml

from flashrank.datasets.download import HubDownload, download, file_sha256, find_manifest_mismatches

SOURCE = HubDownload("toy", "owner/toy", "abc", ("data.txt",), "")


def write_copy(root, version="abc"):
    root.mkdir()
    (root / "data.txt").write_text("content")
    entry = {"path": "data.txt", "sha256": file_sha256(root / "data.txt"), "size_bytes": 7}
    (root / "download.yaml").write_text(yaml.safe_dump({"version": version, "files": [entry]}))


def test_existing_copy_is_verified_instead_of_downloaded(tmp_path):
    write_copy(tmp_path / "toy")
    assert download(SOURCE, tmp_path, "") == tmp_path / "toy"


def test_altered_and_missing_files_are_reported(tmp_path):
    write_copy(tmp_path / "toy")
    (tmp_path / "toy/data.txt").write_text("CONTENT")
    assert find_manifest_mismatches(tmp_path / "toy") == ["altered: data.txt"]
    (tmp_path / "toy/data.txt").unlink()
    assert find_manifest_mismatches(tmp_path / "toy") == ["missing: data.txt"]


def test_other_revision_is_rejected(tmp_path):
    write_copy(tmp_path / "toy", version="old")
    with pytest.raises(RuntimeError, match="revision"):
        download(SOURCE, tmp_path, "")
