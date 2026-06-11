"""
github_fetcher.py — Step 1 of the PR summariser agent.

Responsibility: talk to GitHub and return raw PR data.
No LLM involved here — this module is purely about data retrieval.
"""

import sys
import requests
from github import Github
from github.GithubException import GithubException


def get_pr_data(repo_name: str, pr_number: int, github_token: str) -> dict:
    """
    Fetch everything the summariser will need about a single pull request.

    Parameters
    ----------
    repo_name   : "owner/repo" string, e.g. "torvalds/linux"
    pr_number   : integer PR number shown in the GitHub URL
    github_token: a GitHub personal access token (classic or fine-grained)
                  with at least `repo` (read) scope

    Returns
    -------
    A plain dict with four keys:
        title       – str
        description – str (empty string if the PR body is blank)
        files       – list[str] of changed file paths
        diff        – str of the full unified diff
    """

    # --- 1. Authenticate -------------------------------------------------------
    # Github() accepts a token and returns an authenticated client.
    # Without a token you still get read access to public repos, but the rate
    # limit drops from 5 000 req/hr to just 60, which you'll hit fast on large
    # PRs. Always pass a token.
    gh = Github(github_token)

    # --- 2. Locate the repository ----------------------------------------------
    # get_repo() accepts "owner/repo" and returns a Repository object.
    # It raises GithubException if the token lacks access or the name is wrong.
    try:
        repo = gh.get_repo(repo_name)
    except GithubException as exc:
        raise ValueError(f"Could not access repo '{repo_name}': {exc.data}") from exc

    # --- 3. Locate the pull request --------------------------------------------
    # get_pull() returns a PullRequest object. Raises GithubException (404)
    # if the PR number doesn't exist.
    try:
        pr = repo.get_pull(pr_number)
    except GithubException as exc:
        raise ValueError(
            f"Could not fetch PR #{pr_number} from '{repo_name}': {exc.data}"
        ) from exc

    # --- 4. Extract title and description -------------------------------------
    # pr.title  → the one-line title the author set
    # pr.body   → the Markdown body; GitHub returns None when it's blank,
    #             so we normalise to an empty string
    title = pr.title
    description = pr.body or ""

    # --- 5. Collect changed file paths ----------------------------------------
    # pr.get_files() returns a PaginatedList of File objects.
    # Each File has a .filename attribute (the repo-relative path).
    # We materialise the whole list so callers get a plain list[str].
    files = [f.filename for f in pr.get_files()]

    # --- 6. Fetch the raw unified diff ----------------------------------------
    # PyGithub has no first-class .diff attribute, and its internal
    # requestBlobAndCheck API differs across versions.  Using requests directly
    # is simpler and version-proof: we hit the same GitHub endpoint but set
    # Accept to "application/vnd.github.diff", which makes GitHub return the
    # raw unified diff as plain text instead of JSON.
    diff_resp = requests.get(
        pr.url,
        headers={
            "Authorization": f"token {github_token}",
            "Accept": "application/vnd.github.diff",
        },
        timeout=30,
    )
    diff_resp.raise_for_status()
    diff = diff_resp.text

    return {
        "title": title,
        "description": description,
        "files": files,
        "diff": diff,
    }


# ------------------------------------------------------------------------------
# Quick smoke-test: python github_fetcher.py <owner/repo> <pr_number> <token>
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python github_fetcher.py <owner/repo> <pr_number> <github_token>")
        sys.exit(1)

    repo_arg = sys.argv[1]
    pr_arg = int(sys.argv[2])
    token_arg = sys.argv[3]

    print(f"\nFetching PR #{pr_arg} from {repo_arg} …\n")
    data = get_pr_data(repo_arg, pr_arg, token_arg)

    print(f"Title       : {data['title']}")
    print(f"Description : {data['description'][:120]}{'…' if len(data['description']) > 120 else ''}")
    print(f"Files ({len(data['files'])})  : {data['files']}")
    print(f"Diff length : {len(data['diff'])} characters")
    print("\nFirst 500 chars of diff:")
    print(data["diff"][:500])
