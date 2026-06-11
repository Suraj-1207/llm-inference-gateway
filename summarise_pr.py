"""
summarise_pr.py — Step 2 of the PR summariser agent.

Responsibility: take raw PR data from github_fetcher and produce a
human-readable summary by calling a local Ollama model.
"""

import sys
from openai import OpenAI

from github_fetcher import get_pr_data


# --- Configuration ------------------------------------------------------------

OLLAMA_BASE_URL = "http://localhost:11434/v1"
MODEL = "llama3.2"

# llama3.2 has a ~128 k token context window, but sending a massive diff
# adds latency and rarely improves the summary.  We cap the diff at this
# many characters (~10 k tokens) and tell the model if we truncated it.
MAX_DIFF_CHARS = 40_000


# --- Prompt builders ----------------------------------------------------------

def _build_system_prompt() -> str:
    # A focused system prompt keeps the model on-task.
    # We tell it its role, the output format we want, and what to skip.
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
    # We inline the PR data as plain text inside the user turn.
    # Structured headers make it easy for the model to locate each section.
    title = pr_data["title"]
    description = pr_data["description"] or "(no description provided)"
    files = "\n".join(f"  - {f}" for f in pr_data["files"])

    raw_diff = pr_data["diff"]
    if len(raw_diff) > MAX_DIFF_CHARS:
        # Warn the model so it doesn't hallucinate missing context.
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


# --- Core function ------------------------------------------------------------

def summarise_pr(repo_name: str, pr_number: int, github_token: str) -> str:
    """
    Fetch a GitHub PR and return an LLM-generated summary string.

    Parameters
    ----------
    repo_name    : "owner/repo"
    pr_number    : integer PR number
    github_token : GitHub personal access token

    Returns
    -------
    The model's summary as a plain string.
    """

    # --- 1. Fetch raw data from GitHub ----------------------------------------
    print(f"Fetching PR #{pr_number} from {repo_name} …")
    pr_data = get_pr_data(repo_name, pr_number, github_token)
    print(
        f"  title : {pr_data['title']}\n"
        f"  files : {len(pr_data['files'])} changed\n"
        f"  diff  : {len(pr_data['diff'])} characters"
    )

    # --- 2. Build the prompt --------------------------------------------------
    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(pr_data)

    # --- 3. Connect to Ollama via the OpenAI-compatible endpoint --------------
    # Ollama exposes an OpenAI-compatible REST API at /v1.
    # The openai library doesn't care that the server isn't OpenAI — it just
    # sends the same JSON.  api_key must be a non-empty string; Ollama ignores
    # its value but the client library requires the field to be present.
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

    # --- 4. Send the chat completion request ----------------------------------
    # We use the chat/completions endpoint (messages list) rather than the
    # legacy completions endpoint because it gives us separate system / user
    # turns, which models tend to follow more reliably.
    print("\nSending to Ollama … (this may take a moment)")
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        # temperature=0 makes the output deterministic — good for summaries
        # where creativity isn't the goal.
        temperature=0,
    )

    # --- 5. Extract and return the text ---------------------------------------
    # The response mirrors the OpenAI schema:
    #   response.choices[0].message.content  →  the model's reply string
    summary = response.choices[0].message.content
    return summary


# ------------------------------------------------------------------------------
# CLI: python summarise_pr.py <owner/repo> <pr_number> <github_token>
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python summarise_pr.py <owner/repo> <pr_number> <github_token>")
        sys.exit(1)

    repo_arg = sys.argv[1]
    pr_arg = int(sys.argv[2])
    token_arg = sys.argv[3]

    summary = summarise_pr(repo_arg, pr_arg, token_arg)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(summary)
