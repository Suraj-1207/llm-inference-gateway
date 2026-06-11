"""
agent.py — Step 3 of the PR summariser project.

A ReAct (Reason + Act) agent that reviews a GitHub PR and posts a comment.
Unlike summarise_pr.py (one LLM call, one output), this agent runs a loop:
the LLM decides what tool to call, we run it, feed the result back, and repeat
until the LLM says it's done.
"""

import os
import sys
import json
import time

import groq
from groq import Groq
from github import Github, Auth

from github_fetcher import get_pr_data


# --- Configuration ------------------------------------------------------------

MODEL = "llama-3.3-70b-versatile"


# --- Tool implementations -----------------------------------------------------
# These are plain Python functions — the "real" side of each tool.
# The LLM never calls these directly; it just asks for them by name.
# Our dispatch() function is the bridge.

def fetch_pr_diff(repo_name: str, pr_number: int, github_token: str) -> str:
    """
    Wraps get_pr_data() from github_fetcher and returns a single formatted
    string instead of a dict.  Tool results must be strings — the Groq API
    puts them in the conversation as text, so a plain dict would look ugly
    and confuse the model.
    """
    data = get_pr_data(repo_name, pr_number, github_token)

    files_block = "\n".join(f"  - {f}" for f in data["files"])

    # Apply the same 40 000-char cap used in summarise_pr.py so we don't
    # overflow the model's context window on large PRs.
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
    """
    Posts a Markdown comment on the PR using PyGithub.
    create_issue_comment() works on pull requests because GitHub treats PRs
    as a special kind of issue under the hood.
    """
    gh = Github(auth=Auth.Token(github_token))
    pr = gh.get_repo(repo_name).get_pull(pr_number)
    pr.create_issue_comment(comment)
    return f"Comment posted successfully on {repo_name}#{pr_number}."


# --- Tool schemas (what the LLM sees) -----------------------------------------
# These dicts tell the model what tools exist and what arguments each one takes.
# Notice: github_token is NOT listed here.  The LLM shouldn't handle secrets —
# our dispatch() layer injects it from the CLI args instead.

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


# --- Tool dispatch -------------------------------------------------------------
# A single routing function that maps a tool name to the right Python function
# and injects the github_token that the LLM doesn't know about.

def dispatch(tool_name: str, args: dict, github_token: str) -> str:
    if tool_name == "fetch_pr_diff":
        return fetch_pr_diff(args["repo_name"], args["pr_number"], github_token)
    elif tool_name == "post_pr_comment":
        return post_pr_comment(args["repo_name"], args["pr_number"], args["comment"], github_token)
    else:
        return f"Error: unknown tool '{tool_name}'"


# --- ReAct agent loop ---------------------------------------------------------

def run_agent(repo_name: str, pr_number: int, github_token: str) -> None:
    # Groq() automatically reads GROQ_API_KEY from the environment.
    client = Groq()

    # The messages list IS the agent's memory.  Every turn — whether it comes
    # from the user, the assistant, or a tool — gets appended here.  The model
    # sees the full history on every call, which is how it knows what it has
    # already done and what to do next.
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

    # ── ReAct loop ────────────────────────────────────────────────────────────
    # Each iteration is one full Reason → Act → Observe cycle.
    # The loop runs until the model produces a response with no tool calls,
    # which is its signal that it considers the task complete.
    # MAX_ITERATIONS is a safety net — without it a misbehaving model could
    # loop and rack up API calls indefinitely.
    MAX_ITERATIONS = 10
    for iteration in range(MAX_ITERATIONS):

        # REASON: send the full conversation history to the LLM and ask what
        # to do next.  tool_choice="auto" lets the model decide for itself
        # whether to call a tool or give a final answer.
        #
        # FIX 2 — catch 413 (payload too large) and surface a clear message.
        # Even with history trimming a PR can exceed Groq's limit; this gives
        # the user a meaningful error instead of a raw HTTP traceback.
        #
        # FIX 3 — retry on 429 (rate limit) with exponential backoff.
        # Groq's free tier has tight rate limits.  Waiting 1 s / 2 s / 4 s
        # between attempts is enough to ride out a brief quota reset without
        # hammering the API.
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
                break  # success — exit the retry loop
            except groq.APIStatusError as e:
                if e.status_code == 413:
                    print(
                        "Error: PR diff too large — try a smaller PR or reduce the 40_000-char cap in fetch_pr_diff"
                    )
                    return
                if e.status_code == 429 and attempt < len(retry_delays):
                    continue  # will sleep at top of next iteration
                raise  # any other status code, or retries exhausted — re-raise
        msg = response.choices[0].message

        # Append the assistant's turn to history.  This is crucial: if we
        # didn't add it, the model would forget what it just decided and could
        # loop forever or repeat itself.
        messages.append(msg)

        # CHECK: did the model call any tools, or is it done?
        if not msg.tool_calls:
            # No tool calls means the model has nothing left to do.
            # Its final message is the closing summary — print it and stop.
            print("\nAgent finished.")
            if msg.content:
                print(msg.content)
            break

        # ACT + OBSERVE: the model asked for one or more tools — run each one.
        comment_posted = False
        for tc in msg.tool_calls:
            # tc.function.arguments is a JSON string; parse it into a dict
            # so we can pass individual values to the Python function.
            args = json.loads(tc.function.arguments)

            print(f"[tool call] {tc.function.name}({args})")

            # Run the real Python function and capture its output string.
            result = dispatch(tc.function.name, args, github_token)

            print(f"[tool result] {result[:120]}{'...' if len(result) > 120 else ''}\n")

            # Feed the result back into the conversation as a "tool" message.
            # tool_call_id links this result to the specific call that produced
            # it — Groq requires this when there are multiple tool calls in one
            # turn so it can match each result to the right call.
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

            # Don't rely on the model deciding to stop — enforce it in code.
            # Once a comment is posted the task is done; giving the model another
            # turn just opens the door to duplicate posts (as we saw in testing).
            if tc.function.name == "post_pr_comment":
                comment_posted = True

        if comment_posted:
            print("\nAgent finished — comment posted.")
            break

        # Loop back to REASON — the model now has the tool results in its
        # history and will decide what to do next.

    else:
        # The for-loop exhausted all iterations without the model stopping.
        print(f"\nWarning: agent hit the {MAX_ITERATIONS}-iteration limit and was stopped.")


# --- CLI entry point ----------------------------------------------------------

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
