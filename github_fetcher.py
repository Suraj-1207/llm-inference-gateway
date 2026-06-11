"""
github_fetcher.py — Fetch raw PR data from GitHub.
"""

import sys
import requests
from github import Github
from github.GithubException import GithubException


def get_pr_data(repo_name: str, pr_number: int, github_token: str) -> dict:
    gh = Github(github_token)

    try:
        repo = gh.get_repo(repo_name)
    except GithubException as exc:
        raise ValueError(f"Could not access repo '{repo_name}': {exc.data}") from exc

    try:
        pr = repo.get_pull(pr_number)
    except GithubException as exc:
        raise ValueError(
            f"Could not fetch PR #{pr_number} from '{repo_name}': {exc.data}"
        ) from exc

    title = pr.title
    description = pr.body or ""
    files = [f.filename for f in pr.get_files()]

    # PyGithub has no stable .diff attribute across versions; the raw API with
    # Accept: application/vnd.github.diff is simpler and version-proof.
    diff_resp = requests.get(
        pr.url,
        headers={
            "Authorization": f"token {github_token}",
            "Accept": "application/vnd.github.diff",
        },
        timeout=30,
    )
    diff_resp.raise_for_status()

    return {
        "title": title,
        "description": description,
        "files": files,
        "diff": diff_resp.text,
    }


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python github_fetcher.py <owner/repo> <pr_number> <github_token>")
        sys.exit(1)

    data = get_pr_data(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    print(f"Title       : {data['title']}")
    print(f"Description : {data['description'][:120]}{'…' if len(data['description']) > 120 else ''}")
    print(f"Files ({len(data['files'])})  : {data['files']}")
    print(f"Diff length : {len(data['diff'])} characters")
    print("\nFirst 500 chars of diff:")
    print(data["diff"][:500])
