"""Prepare (and optionally upload) the Gradio app for Hugging Face Spaces.

Usage:
    python deploy_hf.py --dry-run          # build ./hf_space_build only
    HF_TOKEN=... HF_SPACE_ID=user/space python deploy_hf.py

Environment variables (never hardcoded):
    HF_TOKEN       Hugging Face write token
    HF_SPACE_ID    e.g. "username/paris2024-olympics-ml"
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "hf_space_build"

FILES = ["app.py", "compact_model.py", "features.py", "monitoring.py", "wandb_config.py", "requirements.txt"]
DATA_FILES = [
    "athletes.csv",
    "medallists.csv",
    "medals.csv",
    "events.csv",
    "schedules.csv",
    "venues.csv",
    "venue_coordinates.csv",
    "noc_reference.csv",
    "nocs.csv",
]
MODEL_FILES = [
    "model.joblib",
    "model_compact.joblib",
    "metadata.json",
    "metrics.json",
    "wandb_artifact_info.json",
]


def build_staging() -> Path:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    (BUILD / "data").mkdir(parents=True)
    (BUILD / "model").mkdir(parents=True)

    for fname in FILES:
        shutil.copy2(ROOT / fname, BUILD / fname)
    shutil.copy2(ROOT / "README_HF.md", BUILD / "README.md")
    for fname in DATA_FILES:
        shutil.copy2(ROOT / "data" / fname, BUILD / "data" / fname)
    for fname in MODEL_FILES:
        src = ROOT / "model" / fname
        if src.exists():
            shutil.copy2(src, BUILD / "model" / fname)
    return BUILD


def upload(staging: Path):
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required for upload: pip install huggingface_hub"
        ) from exc
    token = os.getenv("HF_TOKEN")
    space_id = os.getenv("HF_SPACE_ID")
    if not token or not space_id:
        raise SystemExit(
            "Set HF_TOKEN and HF_SPACE_ID environment variables to upload, "
            "or use --dry-run to only build the staging folder."
        )
    api = HfApi(token=token)
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(staging),
        repo_id=space_id,
        repo_type="space",
        commit_message="Deploy Paris 2024 analytics & ML Gradio app",
    )
    print(f"Uploaded to https://huggingface.co/spaces/{space_id}")
    print(
        "Add WANDB_API_KEY / WANDB_PROJECT / WANDB_ENTITY as Space secrets/variables "
        "in Settings to enable online W&B monitoring."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Only build the staging folder")
    args = parser.parse_args()
    staging = build_staging()
    print(f"Staging folder ready: {staging}")
    if args.dry_run:
        print("Dry run only — nothing uploaded.")
        return
    upload(staging)


if __name__ == "__main__":
    main()
