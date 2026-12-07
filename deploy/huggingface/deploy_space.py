"""Create (if needed) and update the SmartCine Hugging Face Space from this repository.

Run by .github/workflows/deploy-space.yml on every push to main. Needs:
  secrets.HF_TOKEN         Hugging Face access token with *write* permission
  vars.HF_USERNAME         your Hugging Face username
  secrets.TMDB_READ_TOKEN  TMDB API Read Access Token (stored as a Space secret)
  secrets.REFRESH_TOKEN    any long random string (protects /api/admin/refresh)
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
SPACE_NAME = os.getenv("HF_SPACE_NAME", "SmartCine")
EXCLUDE_TOP = {".github", ".vscode", "notebooks", "site", "tests", "deploy", "data", "instance"}

FRONT_MATTER = """---
title: SmartCine
emoji: 🎬
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: true
short_description: Conversational movie recommender for Indian & world cinema
---

# SmartCine

A conversational, research-grade hybrid movie recommender. Source code, documentation and the
research paper: https://github.com/{repo}

This Space is deployed automatically from GitHub; edit the code there, not here.
"""


def main():
    token, user = os.environ["HF_TOKEN"], os.environ["HF_USERNAME"]
    repo_id = f"{user}/{SPACE_NAME}"
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True, private=False)
    for key in ("TMDB_READ_TOKEN", "REFRESH_TOKEN"):
        if os.getenv(key):
            api.add_space_secret(repo_id, key, os.environ[key])
    api.add_space_variable(repo_id, "TMDB_REGION", os.getenv("TMDB_REGION", "IN"))

    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in files:
            if f.split("/")[0] in EXCLUDE_TOP or f.startswith("docs/screenshots") or f == "README.md":
                continue
            dst = tmp / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, dst)
        (tmp / "README.md").write_text(FRONT_MATTER.replace("{repo}", os.getenv("GITHUB_REPOSITORY", "ArinSrini/SmartCine")))
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(tmp), delete_patterns="**",
                          commit_message=f"Deploy {os.getenv('GITHUB_SHA', 'local')[:7]} from GitHub")
    print(f"Deployed https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    sys.exit(main())
