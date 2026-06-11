"""
summarise_pr.py — One-shot PR summary via a local Ollama model.
"""

import sys
from openai import OpenAI

from github_fetcher import get_pr_data


OLLAMA_BASE_URL = "http://localhost:11434/v1"
MODEL = "llama3.2"
MAX_DIFF_CHARS = 40_000


def _build_system_prompt() -> str:
    return (
        "You are an expert code reviewer. "
        "When given a GitHub pull request, produce a concise summary with these sections:\n"
        "1. **What changed** – one or two sentences on the purpose of the PR.\n"
        "2. **Files touched** – bullet list of the changed files, one line each.\n"
        "3. **Key changes** – the most important code changes in plain English.\n"
        "4. **Potential concerns** – anything that looks risky or worth a closer look.\n"
        "Be direct. Skip filler phrases like 'This PR aims to…'."
    )


def _build_user_prompt(pr_data: dict) -> str:
    title = pr_data["title"]
    description = pr_data["description"] or "(no description provided)"
    files = "\n".join(f"  - {f}" for f in pr_data["files"])

    raw_diff = pr_data["diff"]
    if len(raw_diff) > MAX_DIFF_CHARS:
        # Warn the model explicitly so it doesn't hallucinate the truncated portion.
        diff_block = (
            raw_diff[:MAX_DIFF_CHARS]
            + f"\n\n[diff truncated — {len(raw_diff) - MAX_DIFF_CHARS} characters omitted]"
        )
    else:
        diff_block = raw_diff

    return (
        f"## PR title\n{title}\n\n"
        f"## PR description\n{description}\n\n"
        f"## Changed files\n{files}\n\n"
        f"## Diff\n```diff\n{diff_block}\n```"
    )


def summarise_pr(repo_name: str, pr_number: int, github_token: str) -> str:
    print(f"Fetching PR #{pr_number} from {repo_name} …")
    pr_data = get_pr_data(repo_name, pr_number, github_token)
    print(
        f"  title : {pr_data['title']}\n"
        f"  files : {len(pr_data['files'])} changed\n"
        f"  diff  : {len(pr_data['diff'])} characters"
    )

    # api_key must be a non-empty string; Ollama ignores the value but the client requires the field.
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

    print("\nSending to Ollama … (this may take a moment)")
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": _build_system_prompt()},
            {"role": "user",   "content": _build_user_prompt(pr_data)},
        ],
        temperature=0,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python summarise_pr.py <owner/repo> <pr_number> <github_token>")
        sys.exit(1)

    summary = summarise_pr(sys.argv[1], int(sys.argv[2]), sys.argv[3])

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(summary)
