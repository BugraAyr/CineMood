"""
Optional profile persistence for cloud hosting (e.g. a free Hugging Face Space, whose disk is wiped on restart).

If HF_TOKEN and PROFILE_REPO (a *private* Hugging Face dataset repo, e.g. "username/cinemood-data") are set,
Letterboxd / series profiles are mirrored to that repo after every change and restored at startup.
Without them, profiles simply live in CACHE_DIR (fine when running on your own computer).
"""
import os
import threading
import time

from . import config

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
PROFILE_REPO = os.getenv("PROFILE_REPO", "").strip()
ENABLED = bool(HF_TOKEN and PROFILE_REPO)
_lock = threading.Lock()
_pending = {}


def restore():
    """Download saved profiles at startup."""
    if not ENABLED:
        return
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=PROFILE_REPO, repo_type="dataset", token=HF_TOKEN,
                          local_dir=str(config.CACHE_DIR), allow_patterns=["profiles/*", "tv_profiles/*"])
        print(f"   ✓ Profiles restored from {PROFILE_REPO}")
    except Exception as e:
        print(f"   ⚠ Profile restore skipped: {e}")


def _flush():
    time.sleep(3)          # debounce: several saves in a row -> one upload each
    with _lock:
        items = list(_pending.items())
        _pending.clear()
    if not items:
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=HF_TOKEN)
        for rel, path in items:
            api.upload_file(path_or_fileobj=str(path), path_in_repo=rel, repo_id=PROFILE_REPO,
                            repo_type="dataset", commit_message=f"update {rel}")
    except Exception as e:
        print(f"   ⚠ Profile backup failed: {e}")


def backup(path):
    """Queue a profile file for upload (non-blocking)."""
    if not ENABLED:
        return
    rel = os.path.relpath(path, config.CACHE_DIR).replace(os.sep, "/")
    with _lock:
        first = not _pending
        _pending[rel] = path
    if first:
        threading.Thread(target=_flush, daemon=True).start()
