"""HF checkpoint transfer helper: checksums, private-repo guard, token handling. No network.

huggingface_hub is replaced by a fake module, so nothing is uploaded or downloaded.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "hf_FAKEWRITE-do-not-print-789"


def _load():
    spec = importlib.util.spec_from_file_location("hf_checkpoint", ROOT / "scripts/v2/hf_checkpoint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hfc = _load()


def _folder(tmp_path: Path, name: str = "ckpt") -> Path:
    folder = tmp_path / name
    (folder / "actor").mkdir(parents=True)
    (folder / "actor" / "model.bin").write_bytes(b"weights")
    (folder / "config.json").write_text("{}")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(folder)}"
             for p in sorted(folder.rglob("*")) if p.is_file()]
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return folder


def test_verify_accepts_a_good_folder_and_rejects_a_changed_or_missing_file(tmp_path):
    folder = _folder(tmp_path)
    assert hfc.verify_sha256sums(folder) == 2
    (folder / "actor" / "model.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        hfc.verify_sha256sums(folder)
    folder2 = _folder(tmp_path, "other")
    (folder2 / "config.json").unlink()
    with pytest.raises(ValueError, match="sha256 mismatch"):
        hfc.verify_sha256sums(folder2)


def test_verify_needs_a_sums_file(tmp_path):
    (tmp_path / "x").write_text("x")
    with pytest.raises(ValueError, match="no SHA256SUMS"):
        hfc.verify_sha256sums(tmp_path)


def test_names_are_checked_before_any_network_use():
    with pytest.raises(SystemExit, match="bad repo id"):
        hfc._check_names("no-namespace", "step10")
    with pytest.raises(SystemExit, match="bad revision"):
        hfc._check_names("me/tiny-eyes-v2-x", "main")
    hfc._check_names("me/tiny-eyes-v2-x", "step10")


class _FakeApi:
    created, uploads, branches, token_seen = [], [], [], []
    private = True

    def __init__(self, token=None):
        _FakeApi.token_seen.append(token)

    def create_repo(self, repo_id, **kwargs):
        _FakeApi.created.append((repo_id, kwargs))

    def repo_info(self, repo_id, repo_type="model"):
        return types.SimpleNamespace(private=_FakeApi.private)

    def create_branch(self, repo_id, branch, **kwargs):
        _FakeApi.branches.append((repo_id, branch))

    def upload_folder(self, **kwargs):
        _FakeApi.uploads.append(kwargs)
        return types.SimpleNamespace(oid="abc123")


@pytest.fixture
def fake_hub(monkeypatch):
    _FakeApi.created, _FakeApi.uploads, _FakeApi.branches = [], [], []
    _FakeApi.token_seen, _FakeApi.private = [], True
    module = types.ModuleType("huggingface_hub")
    module.HfApi = _FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return module


def test_push_creates_a_private_repo_branch_and_uploads_with_the_write_token(tmp_path, fake_hub, capsys):
    folder = _folder(tmp_path)
    token_file = tmp_path / "tok"
    token_file.write_text(TOKEN + "\n")
    result = hfc.push(folder, "me/tiny-eyes-v2-run1", "step10", token_file, run="run1")
    assert _FakeApi.created == [("me/tiny-eyes-v2-run1", {"repo_type": "model", "private": True,
                                                          "exist_ok": True})]
    assert _FakeApi.branches == [("me/tiny-eyes-v2-run1", "step10")]
    upload = _FakeApi.uploads[0]
    assert upload["revision"] == "step10" and upload["ignore_patterns"] == [".ok"]
    assert upload["folder_path"] == str(folder)
    assert _FakeApi.token_seen == [TOKEN]
    assert result["files"] == 2 and result["commit"] == "abc123"
    assert TOKEN not in json.dumps(result)


def test_push_refuses_an_existing_public_repo_and_uploads_nothing(tmp_path, fake_hub):
    _FakeApi.private = False
    token_file = tmp_path / "tok"
    token_file.write_text(TOKEN)
    with pytest.raises(SystemExit, match="not private"):
        hfc.push(_folder(tmp_path), "me/tiny-eyes-v2-run1", "step10", token_file)
    assert _FakeApi.uploads == []


def test_push_needs_a_write_token_file_and_a_good_checksum_file(tmp_path, fake_hub):
    empty = tmp_path / "empty"
    empty.write_text("  \n")
    with pytest.raises(SystemExit, match="no write token"):
        hfc.push(_folder(tmp_path, "first"), "me/x", "step10", empty)
    with pytest.raises(SystemExit, match="no write token"):
        hfc.push(_folder(tmp_path, "second"), "me/x", "step10", tmp_path / "absent")
    token_file = tmp_path / "tok"
    token_file.write_text(TOKEN)
    folder = _folder(tmp_path, "bad")
    (folder / "config.json").write_text("changed after hashing")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        hfc.push(folder, "me/x", "step10", token_file)
    assert _FakeApi.uploads == []


def test_pull_downloads_then_verifies_sha256(tmp_path, fake_hub, monkeypatch):
    source = _folder(tmp_path, "remote")

    def fake_snapshot_download(repo_id, revision, repo_type, local_dir):
        assert (repo_id, revision, repo_type) == ("me/tiny-eyes-v2-run1", "step10", "model")
        target = Path(local_dir)
        for p in source.rglob("*"):
            if p.is_file():
                (target / p.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
                (target / p.relative_to(source)).write_bytes(p.read_bytes())
        return local_dir

    fake_hub.snapshot_download = fake_snapshot_download
    result = hfc.pull("me/tiny-eyes-v2-run1", "step10", tmp_path / "dest")
    assert result["verified"] is True and result["files"] == 2


def test_pull_fails_when_a_downloaded_file_does_not_match(tmp_path, fake_hub):
    source = _folder(tmp_path, "remote")
    (source / "config.json").write_text("corrupted in transit")

    def fake_snapshot_download(repo_id, revision, repo_type, local_dir):
        for p in source.rglob("*"):
            if p.is_file():
                target = Path(local_dir) / p.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(p.read_bytes())
        return local_dir

    fake_hub.snapshot_download = fake_snapshot_download
    with pytest.raises(ValueError, match="sha256 mismatch"):
        hfc.pull("me/tiny-eyes-v2-run1", "step10", tmp_path / "dest")


def test_cli_verify_and_bad_arguments(tmp_path, capsys):
    folder = _folder(tmp_path)
    assert hfc.main(["verify", "--folder", str(folder)]) == 0
    assert json.loads(capsys.readouterr().out) == {"files": 2, "verified": True}
    with pytest.raises(SystemExit):
        hfc.main(["push", "--folder", str(folder), "--repo-id", "bad", "--revision", "step1",
                  "--token-file", str(tmp_path / "tok")])
