"""Upload dataset/ (images, metadata.csv, README.md card) to a Hugging Face
dataset repo in ONE commit.

Log in first (once):   huggingface-cli login      (or set HF_TOKEN)
Then:                  python data/upload_hf.py --repo <hf-username>/penn-image2gps-776556
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. your-hf-username/penn-image2gps-776556")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT / "dataset"),
        repo_id=args.repo,
        repo_type="dataset",
        allow_patterns=["images/*.jpg", "metadata.csv", "README.md"],
        commit_message="Group 776556 Image2GPS dataset: 703 photos",
    )
    print(f"https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
