"""
agent.py — ReAct agent that reviews a GitHub PR and posts a comment.
"""

import os
import sys
import json
import time

import groq
from groq import Groq
from github import Github, Auth

from github_fetcher import get_pr_data


MODEL = "llama-3.3-70b-versatile"


def fetch_pr_diff(repo_name: str, pr_number: int, github_token: str) -> str:
    data = get_pr_data(repo_name, pr_number, github_token)
    files_block = "\n".join(f"  - {f}" for f in data["files"])
    diff = data["diff"]
    if len(diff) > 40_000:
        diff = diff[:40_000] + f"\n\n[diff truncated — {len(diff) - 40_000} chars omitted]"
    return (
        f"Title: {data['title']}\n\n"
        f"Description: {data['description'] or '(none)'}\n\n"
        f"Files changed:\n{files_block}\n\n"
        f"Diff:\n{diff}"
    )


def post_pr_comment(repo_name: str, pr_number: int, comment: str, github_token: str) -> str:
    gh = Github(auth=Auth.Token(github_token))
    pr = gh.get_repo(repo_name).get_pull(pr_number)
    pr.create_issue_comment(comment)
    return f"Comment posted successfully on {repo_name}#{pr_number}."


# github_token is intentionally absent from the schema — the LLM shouldn't
# handle secrets. dispatch() injects it from CLI args.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_pr_diff",
            "description": (
                "Fetch a GitHub pull request's title, description, "
                "list of changed files, and unified diff."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_name": {
                        "type": "string",
                        "description": "GitHub repo in owner/repo format, e.g. psf/requests",
                    },
                    "pr_number": {
                        "type": "integer",
                        "description": "The pull request number shown in the GitHub URL",
                    },
                },
                "required": ["repo_name", "pr_number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "post_pr_comment",
            "description": "Post a Markdown review comment on a GitHub pull request.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_name": {
                        "type": "string",
                        "description": "GitHub repo in owner/repo format",
                    },
                    "pr_number": {
                        "type": "integer",
                        "description": "The pull request number",
                    },
                    "comment": {
                        "type": "string",
                        "description": "The Markdown body of the review comment",
                    },
                },
                "required": ["repo_name", "pr_number", "comment"],
            },
        },
    },
]


def dispatch(tool_name: str, args: dict, github_token: str) -> str:
    if tool_name == "fetch_pr_diff":
        return fetch_pr_diff(args["repo_name"], args["pr_number"], github_token)
    elif tool_name == "post_pr_comment":
        return post_pr_comment(args["repo_name"], args["pr_number"], args["comment"], github_token)
    else:
        return f"Error: unknown tool '{tool_name}'"


def run_agent(repo_name: str, pr_number: int, github_token: str) -> None:
    client = Groq()
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert code reviewer. Follow these steps exactly:\n"
                "1. Call fetch_pr_diff once to read the PR.\n"
                "2. Read the tool result carefully — title, description, files changed, and diff.\n"
                "3. Call post_pr_comment exactly once with your complete review.\n"
                "4. Stop — do not call any tool again after posting the comment.\n\n"
                "CRITICAL rules for your review:\n"
                "- Only mention files, functions, and changes that actually appear in the diff you received.\n"
                "- Never invent, guess, or hallucinate content that was not in the tool result.\n"
                "- If the diff was truncated, say so and review only what you can see.\n"
                "- Your review must name the actual files changed and describe the real changes.\n"
                "- Use Markdown. Be direct and specific. Never use placeholder text like [...]."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Please review PR #{pr_number} in the repo {repo_name}. "
                "Fetch the diff, analyse it, then post your review as a comment."
            ),
        },
    ]

    print(f"\nStarting agent for {repo_name} PR #{pr_number} ...\n")

    MAX_ITERATIONS = 10
    for iteration in range(MAX_ITERATIONS):
        response = None
        retry_delays = [1, 2, 4]
        for attempt, delay in enumerate([0] + retry_delays):
            if delay:
                print(f"[rate limit] waiting {delay}s before retry {attempt}/{len(retry_delays)} ...")
                time.sleep(delay)
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                )
                break
            except groq.APIStatusError as e:
                if e.status_code == 413:
                    print("Error: PR diff too large — try a smaller PR or reduce the 40_000-char cap in fetch_pr_diff")
                    return
                if e.status_code == 429 and attempt < len(retry_delays):
                    continue
                raise

        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print("\nAgent finished.")
            if msg.content:
                print(msg.content)
            break

        comment_posted = False
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            print(f"[tool call] {tc.function.name}({args})")
            result = dispatch(tc.function.name, args, github_token)
            print(f"[tool result] {result[:120]}{'...' if len(result) > 120 else ''}\n")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })
            # Enforce termination in code — trusting the model to stop after
            # posting led to duplicate comments in early testing.
            if tc.function.name == "post_pr_comment":
                comment_posted = True

        if comment_posted:
            print("\nAgent finished — comment posted.")
            break
    else:
        print(f"\nWarning: agent hit the {MAX_ITERATIONS}-iteration limit and was stopped.")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python agent.py <owner/repo> <pr_number> <github_token>")
        sys.exit(1)

    if not os.environ.get("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY environment variable is not set.")
        print("Get a free key at https://console.groq.com and run:")
        print("  export GROQ_API_KEY=gsk_yourkey")
        sys.exit(1)

    run_agent(
        repo_name=sys.argv[1],
        pr_number=int(sys.argv[2]),
        github_token=sys.argv[3],
    )
