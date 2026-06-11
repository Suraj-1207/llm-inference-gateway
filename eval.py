"""
eval.py — Offline evaluation harness for the PR summariser.

Runs the summariser against 5 fixed public PRs, scores each summary with
an LLM judge, saves results to evals/results.jsonl, and prints a table.
"""

import json
import os
import sys
from datetime import datetime, timezone

from groq import Groq

from github_fetcher import get_pr_data


# --- Configuration ------------------------------------------------------------

MODEL = "llama-3.3-70b-versatile"
DIFF_CAP = 40_000  # same cap used across all scripts in this project

TEST_PRS = [
    {"repo": "psf/requests",             "pr": 6710},
    {"repo": "pallets/flask",            "pr": 5453},
    {"repo": "encode/httpx",             "pr": 3200},
    {"repo": "httpie/cli",               "pr": 1584},
    {"repo": "tiangolo/fastapi",         "pr": 12000},
    {"repo": "Suraj-1207/pr-agent-test", "pr": 1},    # tiny PR — expect lower scores
]

EVALS_DIR = "evals"
RESULTS_FILE = os.path.join(EVALS_DIR, "results.jsonl")


# --- Summariser ---------------------------------------------------------------

def summarise(pr_data: dict, client: Groq) -> str:
    """
    Generate a plain-text summary of the PR using a single Groq call.
    No agent loop — just one system + user message, one response.
    """
    diff = pr_data["diff"]
    if len(diff) > DIFF_CAP:
        diff = diff[:DIFF_CAP] + f"\n\n[diff truncated — {len(diff) - DIFF_CAP} chars omitted]"

    files_block = "\n".join(f"  - {f}" for f in pr_data["files"])

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a code reviewer. Given a PR diff, write a concise summary covering:\n"
                    "1. What changed (be specific — name files and functions)\n"
                    "2. Key observations\n"
                    "3. Any concerns or risks\n"
                    "Only reference content that appears in the diff. Never invent details."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Title: {pr_data['title']}\n\n"
                    f"Description: {pr_data['description'] or '(none)'}\n\n"
                    f"Files changed:\n{files_block}\n\n"
                    f"Diff:\n{diff}"
                ),
            },
        ],
    )
    return response.choices[0].message.content.strip()


# --- LLM-as-judge scorer ------------------------------------------------------
#
# Why LLM-as-judge works:
#   The judge has seen thousands of code reviews in training and can assess
#   whether a summary is grounded in the diff, covers the important changes,
#   and would actually help a reviewer — all things that are hard to check
#   with deterministic rules.
#
# Limitations to be aware of:
#   - Self-serving bias: the judge is the same model that wrote the summary,
#     so it may rate its own output generously.
#   - No ground truth: there is no "correct" score to verify against.
#   - Prompt sensitivity: small wording changes in the judge prompt can shift
#     scores noticeably. Treat scores as relative signals, not absolute truth.
#   - Consistency: the same (diff, summary) pair can score differently across
#     runs due to sampling randomness.

def score(pr_data: dict, summary: str, client: Groq) -> dict:
    """
    Ask the LLM to score the summary on three dimensions (1-5 each).
    Returns a dict with keys: accuracy, usefulness, missed_issues, and per-dimension reasons.

    We pass the full diff so the judge can verify the summary against actual changes,
    not just assess the summary text in isolation.

    Few-shot examples are passed as real conversation turns (user/assistant pairs)
    rather than described in the system prompt. This works better because the model
    has learned from training to follow patterns it sees in conversation history —
    it will mirror the scoring style of the examples much more reliably than it
    follows textual instructions about what scores should look like.
    """
    diff = pr_data["diff"]
    if len(diff) > DIFF_CAP:
        diff = diff[:DIFF_CAP] + "\n\n[diff truncated]"

    system_prompt = (
        "You are a strict code review quality evaluator. "
        "Score PR summaries on three dimensions (1-5 each).\n\n"
        "ACCURACY: does the summary correctly describe what changed?\n"
        "USEFULNESS: would this help a reviewer understand the PR?\n"
        "MISSED_ISSUES: did it flag important concerns?\n\n"
        "Use the full 1-5 range. A score of 3 means adequate, not bad. "
        "Reserve 4-5 for summaries that name specific functions and files "
        "from the actual diff. Most summaries score 2-4.\n\n"
        "First write a 'critique' listing specific flaws, then score based on it. "
        "Return JSON: {\"critique\": \"...\", "
        "\"accuracy\": N, \"accuracy_reason\": \"...\", "
        "\"usefulness\": N, \"usefulness_reason\": \"...\", "
        "\"missed_issues\": N, \"missed_issues_reason\": \"...\"}"
    )

    # --- Few-shot examples as conversation turns ----------------------------
    # Each example is a user message (diff + summary) followed by an assistant
    # message (the correct JSON scores). Three examples anchor the full range:
    # bad (1-2), average (3), good (4-5).

    ex1_user = (
        "=== PR DIFF ===\n"
        "Title: Add email validation\n\n"
        "Diff:\n"
        "+def validate_email(email: str) -> bool:\n"
        "+    if '@' not in email:\n"
        "+        return False\n"
        "+    domain = email.split('@')[1]\n"
        "+    return len(domain) > 0\n\n"
        "=== SUMMARY TO SCORE ===\n"
        "This PR makes some changes to the codebase and improves functionality."
    )
    ex1_assistant = json.dumps({
        "critique": "Completely generic — names no functions, files, or actual changes. Could describe any PR in any codebase.",
        "accuracy": 1,
        "accuracy_reason": "Mentions no specific function, file, or change from the diff.",
        "usefulness": 1,
        "usefulness_reason": "A reviewer learns nothing — they still need to read the entire diff.",
        "missed_issues": 1,
        "missed_issues_reason": "Fails to flag that no tests were added and edge cases like multiple @ symbols are unhandled.",
    })

    ex2_user = (
        "=== PR DIFF ===\n"
        "Title: Add email validation\n\n"
        "Diff:\n"
        "+def validate_email(email: str) -> bool:\n"
        "+    if '@' not in email:\n"
        "+        return False\n"
        "+    domain = email.split('@')[1]\n"
        "+    return len(domain) > 0\n\n"
        "=== SUMMARY TO SCORE ===\n"
        "This PR adds email validation to the project."
    )
    ex2_assistant = json.dumps({
        "critique": "Mentions the right feature area but doesn't name the function, file, or implementation detail. Too vague to be genuinely useful.",
        "accuracy": 3,
        "accuracy_reason": "Correctly identifies that email validation was added, but omits the function name and how it works.",
        "usefulness": 3,
        "usefulness_reason": "A reviewer knows roughly what the PR does but still needs to read the diff to understand the approach.",
        "missed_issues": 3,
        "missed_issues_reason": "Does not flag missing tests or edge cases like multiple @ symbols or empty local part.",
    })

    ex3_user = (
        "=== PR DIFF ===\n"
        "Title: Add email validation\n\n"
        "Diff:\n"
        "+def validate_email(email: str) -> bool:\n"
        "+    if '@' not in email:\n"
        "+        return False\n"
        "+    domain = email.split('@')[1]\n"
        "+    return len(domain) > 0\n\n"
        "=== SUMMARY TO SCORE ===\n"
        "Adds validate_email(email: str) to utils.py. Checks for @ symbol and "
        "non-empty domain. No tests added — concern for edge cases like multiple @ symbols."
    )
    ex3_assistant = json.dumps({
        "critique": "Specific and accurate. Minor gap: does not mention the function checks for a non-empty local part before @.",
        "accuracy": 5,
        "accuracy_reason": "Names the exact function signature, file, and logic from the diff.",
        "usefulness": 5,
        "usefulness_reason": "Reviewer knows exactly what was added and what to scrutinise — no need to read the full diff first.",
        "missed_issues": 4,
        "missed_issues_reason": "Correctly flags missing tests and the multiple-@ edge case but doesn't mention empty-local-part handling.",
    })
    # -------------------------------------------------------------------------

    actual_user = (
        f"=== PR DIFF ===\n"
        f"Title: {pr_data['title']}\n\n"
        f"Diff:\n{diff}\n\n"
        f"=== SUMMARY TO SCORE ===\n{summary}"
    )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": ex1_user},
            {"role": "assistant", "content": ex1_assistant},
            {"role": "user",      "content": ex2_user},
            {"role": "assistant", "content": ex2_assistant},
            {"role": "user",      "content": ex3_user},
            {"role": "assistant", "content": ex3_assistant},
            {"role": "user",      "content": actual_user},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


# --- Persistence --------------------------------------------------------------

def save_result(result: dict) -> None:
    os.makedirs(EVALS_DIR, exist_ok=True)
    with open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(result) + "\n")


# --- Table printer ------------------------------------------------------------

def print_table(results: list) -> None:
    if not results:
        print("No results to display.")
        return

    repo_w = max(len(r.get("repo", "ERROR")) for r in results) + 2
    header = (
        f"{'repo':<{repo_w}} {'PR':>6}  {'accuracy':>8}  {'usefulness':>10}  {'missed_issues':>13}  title"
    )
    sep = "─" * (repo_w + 50)

    print()
    print(header)
    print(sep)

    acc_total = use_total = miss_total = 0
    scored = 0

    for r in results:
        if "error" in r:
            print(f"{r['repo']:<{repo_w}} {r['pr']:>6}  {'ERROR':>8}  {'':>10}  {'':>13}  {r['error']}")
            continue
        acc  = r["accuracy"]
        use  = r["usefulness"]
        miss = r["missed_issues"]
        title = r["title"][:50]
        print(f"{r['repo']:<{repo_w}} {r['pr']:>6}  {acc:>8}  {use:>10}  {miss:>13}  {title}")
        acc_total += acc
        use_total += use
        miss_total += miss
        scored += 1

    if scored:
        print(sep)
        print(
            f"{'Average':<{repo_w}} {'':>6}  {acc_total/scored:>8.1f}  "
            f"{use_total/scored:>10.1f}  {miss_total/scored:>13.1f}"
        )
    print()


# --- Entry point --------------------------------------------------------------

def main() -> None:
    github_token = os.environ.get("GITHUB_TOKEN") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not github_token:
        print("Usage: python3 eval.py <github_token>")
        print("       or set GITHUB_TOKEN in the environment.")
        sys.exit(1)

    if not os.environ.get("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY environment variable is not set.")
        sys.exit(1)

    client = Groq()
    results = []

    for entry in TEST_PRS:
        repo, pr_num = entry["repo"], entry["pr"]
        print(f"Evaluating {repo}#{pr_num} ...", end=" ", flush=True)
        try:
            pr_data = get_pr_data(repo, pr_num, github_token)
            summary = summarise(pr_data, client)
            scores  = score(pr_data, summary, client)

            result = {
                "timestamp":            datetime.now(timezone.utc).isoformat(),
                "repo":                 repo,
                "pr":                   pr_num,
                "title":                pr_data["title"],
                "accuracy":             scores["accuracy"],
                "accuracy_reason":      scores.get("accuracy_reason", ""),
                "usefulness":           scores["usefulness"],
                "usefulness_reason":    scores.get("usefulness_reason", ""),
                "missed_issues":        scores["missed_issues"],
                "missed_issues_reason": scores.get("missed_issues_reason", ""),
                "critique":             scores.get("critique", ""),
                "summary":              summary[:300],
            }
            save_result(result)
            results.append(result)
            print(
                f"accuracy={scores['accuracy']}  "
                f"usefulness={scores['usefulness']}  "
                f"missed_issues={scores['missed_issues']}"
            )

        except Exception as e:
            print(f"FAILED — {e}")
            results.append({"repo": repo, "pr": pr_num, "error": str(e)})

    print_table(results)
    print(f"Full results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
