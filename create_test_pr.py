import sys
from github import Github, Auth, GithubException

token = sys.argv[1]
REPO_NAME = "pr-agent-test"

gh = Github(auth=Auth.Token(token))
user = gh.get_user()
login = user.login
full_name = f"{login}/{REPO_NAME}"

try:
    repo = user.create_repo(REPO_NAME, private=False, auto_init=True)
    print(f"Created repo: {full_name}")
except GithubException:
    repo = gh.get_repo(full_name)
    print(f"Reusing existing repo: {full_name}")

base_sha = repo.get_branch(repo.default_branch).commit.sha

try:
    repo.create_git_ref("refs/heads/feature/add-greeting", sha=base_sha)
    print("Created branch: feature/add-greeting")
except GithubException:
    print("Reusing existing branch: feature/add-greeting")

try:
    repo.create_file(
        "hello.py",
        "add greet() function",
        'def greet(name: str) -> str:\n    return f"Hello, {name}!"\n',
        branch="feature/add-greeting",
    )
    print("Committed hello.py")
except GithubException:
    print("hello.py already exists, skipping")

try:
    pr = repo.create_pull(
        title="Add greet() helper function",
        body="Adds a simple `greet(name)` function.\n\nTest PR for the pr-agent project.",
        head="feature/add-greeting",
        base=repo.default_branch,
    )
    print(f"Opened PR #{pr.number}")
except GithubException:
    pr = list(repo.get_pulls(state="open", head=f"{login}:feature/add-greeting"))[0]
    print(f"Reusing existing PR #{pr.number}")

print(f"\nNow run:")
print(f"  ! python3 agent.py {full_name} {pr.number} $GITHUB_TOKEN")
