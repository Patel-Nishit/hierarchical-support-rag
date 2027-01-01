"""Step 1: download the Supabase guides (Apache-2.0) as MDX files.

We sparse-clone only apps/docs/content/guides from the Supabase repo, so we get
~7 MB of docs instead of the whole monorepo. Re-running updates to the latest commit.
"""

import subprocess
from pathlib import Path

REPO_URL = "https://github.com/supabase/supabase.git"
DOCS_PATH = "apps/docs/content/guides"
PARTIALS_PATH = "apps/docs/content/_partials"  # shared snippets pages include via <$Partial>
CLONE_DIR = Path("data/raw/supabase")


def git(*args: str, cwd: Path | None = None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def fetch() -> Path:
    if (CLONE_DIR / ".git").exists():
        git("sparse-checkout", "set", DOCS_PATH, PARTIALS_PATH, cwd=CLONE_DIR)
        git("fetch", "--depth", "1", "origin", cwd=CLONE_DIR)
        git("reset", "--hard", "FETCH_HEAD", cwd=CLONE_DIR)
    else:
        CLONE_DIR.parent.mkdir(parents=True, exist_ok=True)
        # blob:none + depth 1 + sparse = download only the files we check out.
        git("clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO_URL, str(CLONE_DIR))
        git("sparse-checkout", "set", DOCS_PATH, PARTIALS_PATH, cwd=CLONE_DIR)
    return CLONE_DIR / DOCS_PATH


def main() -> None:
    docs_dir = fetch()
    pages = sorted(docs_dir.rglob("*.mdx"))
    assert pages, f"no .mdx files found in {docs_dir}"
    commit = git("rev-parse", "--short", "HEAD", cwd=CLONE_DIR)
    print(f"Fetched {len(pages)} pages from supabase@{commit} into {docs_dir}")


if __name__ == "__main__":
    main()
