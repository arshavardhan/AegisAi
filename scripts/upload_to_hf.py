"""
Upload AegisAI Space to Hugging Face Spaces.
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from huggingface_hub import HfApi, create_repo

def main():
    parser = argparse.ArgumentParser(description="Upload AegisAI to Hugging Face Spaces")
    parser.add_argument("--repo-id", required=True, help="Your Hugging Face repo ID in format 'username/space-name' (e.g. 'alice/aegis-ai')")
    parser.add_argument("--token", default=None, help="Your Hugging Face access token (optional if logged in via `huggingface-cli login`)")
    parser.add_argument("--folder", default="hf_space_static", help="Folder to upload (default: 'hf_space_static')")
    args = parser.parse_args()

    space_dir = Path(__file__).resolve().parent.parent / args.folder
    if not space_dir.exists():
        print(f"Error: Folder {space_dir} does not exist.", file=sys.stderr)
        sys.exit(1)

    print("Connecting to Hugging Face Hub...")
    api = HfApi(token=args.token)

    sdk = "static" if "static" in args.folder else "gradio"
    print(f"Ensuring Space '{args.repo_id}' exists with {sdk} SDK...")
    create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk=sdk,
        token=args.token,
        exist_ok=True,
    )

    print(f"Uploading files from {space_dir}...")
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "space"
        shutil.copytree(
            space_dir,
            staging,
            ignore=shutil.ignore_patterns("aegis", "__pycache__"),
        )
        if sdk == "gradio":
            # Ship the current package instead of a stale copy of it.
            shutil.copytree(
                space_dir.parent / "aegis",
                staging / "aegis",
                ignore=shutil.ignore_patterns("__pycache__", "data"),
            )
        api.upload_folder(
            folder_path=str(staging),
            repo_id=args.repo_id,
            repo_type="space",
            token=args.token,
        )

    print("\nDeployment complete!")
    print("Your public Hugging Face Space is live at:")
    print(f"   https://huggingface.co/spaces/{args.repo_id}\n")

if __name__ == "__main__":
    main()
