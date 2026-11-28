"""Checkpoint transfer through a PRIVATE Hugging Face model repo, one branch per saved step.

  push (GPU box)   hf_checkpoint.py push --folder DIR --repo-id NS/NAME --revision step20 \
                       --token-file /workspace/secrets/hf_write_token [--run RUN]
  pull (this Mac)  hf_checkpoint.py pull --repo-id NS/NAME --revision step20 --dest DIR
  verify           hf_checkpoint.py verify --folder DIR        (SHA256SUMS in DIR)

push: checks the box's SHA256SUMS first, then creates the repo private if it is missing, refuses an
existing repo that is not private, creates the branch and uploads the folder with upload_folder
(hf_transfer when it is installed). The WRITE token comes only from --token-file. It is never
printed, never put on a command line and never stored by this script.

pull: snapshot_download with the local READ token (huggingface_hub's default login), then every file
listed in SHA256SUMS is checked by sha256. Exit 1 on any mismatch; the caller decides what to keep.

The local token in this workspace is read-only, so push needs a separate WRITE token on the box.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
REVISION = re.compile(r"^step[0-9]+$")
SUMS = "SHA256SUMS"
IGNORE = [".ok"]  # the box's own completion marker is not part of the checkpoint


def _configure_transfer() -> None:
    """huggingface_hub reads HF_HUB_ENABLE_HF_TRANSFER at import time: enable it only if installed."""
    if "HF_HUB_ENABLE_HF_TRANSFER" not in os.environ:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1" if importlib.util.find_spec("hf_transfer") else "0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256sums(folder: Path) -> int:
    """Check every 'sha256  path' line of SHA256SUMS in folder. Returns the number of files."""
    sums = folder / SUMS
    if not sums.is_file():
        raise ValueError(f"no {SUMS} in {folder}")
    lines = [line for line in sums.read_text().splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"empty {SUMS} in {folder}")
    bad = []
    for line in lines:
        digest, _, rel = line.partition("  ")
        target = folder / rel
        if not rel or not target.is_file() or sha256_file(target) != digest:
            bad.append(rel or line)
    if bad:
        raise ValueError(f"sha256 mismatch in {len(bad)} file(s), e.g. {bad[:3]}")
    return len(lines)


def _check_names(repo_id: str, revision: str) -> None:
    if not REPO_ID.match(repo_id):
        raise SystemExit(f"bad repo id: {repo_id!r} (expected namespace/name)")
    if not REVISION.match(revision):
        raise SystemExit(f"bad revision: {revision!r} (expected step<N>)")


def push(folder: Path, repo_id: str, revision: str, token_file: Path, run: str = "",
         repo_type: str = "model") -> dict:
    _check_names(repo_id, revision)
    token = token_file.read_text().strip() if token_file.is_file() else ""
    if not token:
        raise SystemExit(f"no write token in {token_file} (the local token is read-only)")
    files = verify_sha256sums(folder)  # refuse to upload what the box did not hash
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    if not getattr(api.repo_info(repo_id, repo_type=repo_type), "private", False):
        raise SystemExit(f"refusing to upload: {repo_id} exists and is not private")
    api.create_branch(repo_id, branch=revision, repo_type=repo_type, exist_ok=True)
    commit = api.upload_folder(repo_id=repo_id, folder_path=str(folder), revision=revision,
                               repo_type=repo_type, ignore_patterns=IGNORE,
                               commit_message=f"{run or 'pilot'} {revision}")
    return {"repo_id": repo_id, "revision": revision, "files": files,
            "commit": getattr(commit, "oid", None) or str(commit)}


def pull(repo_id: str, revision: str, dest: Path) -> dict:
    _check_names(repo_id, revision)
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, revision=revision, repo_type="model", local_dir=str(dest))
    files = verify_sha256sums(dest)
    return {"repo_id": repo_id, "revision": revision, "dest": str(dest), "files": files,
            "verified": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_push = sub.add_parser("push")
    p_push.add_argument("--folder", type=Path, required=True)
    p_push.add_argument("--repo-id", required=True)
    p_push.add_argument("--revision", required=True)
    p_push.add_argument("--token-file", type=Path, required=True)
    p_push.add_argument("--run", default="")
    p_push.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    p_pull = sub.add_parser("pull")
    p_pull.add_argument("--repo-id", required=True)
    p_pull.add_argument("--revision", required=True)
    p_pull.add_argument("--dest", type=Path, required=True)
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "verify":
        print(json.dumps({"files": verify_sha256sums(args.folder), "verified": True}))
        return 0
    _configure_transfer()
    if args.cmd == "push":
        result = push(args.folder, args.repo_id, args.revision, args.token_file, args.run,
                      args.repo_type)
    else:
        result = pull(args.repo_id, args.revision, args.dest)
    print(json.dumps(result))  # never contains a token
    return 0


if __name__ == "__main__":
    sys.exit(main())
