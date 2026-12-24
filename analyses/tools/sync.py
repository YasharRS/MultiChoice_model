"""Explicitly publish reviewed analysis records, never unrelated repository changes."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
REMOTE = "https://github.com/YasharRS/MultiChoice_model.git"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO).decode("utf-8").strip()


def remote_head():
    return git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()[0]


def run():
    if (git("remote", "get-url", "origin") != REMOTE or
            git("remote", "get-url", "--push", "--all", "origin") != REMOTE or
            git("branch", "--show-current") != "main"):
        raise SystemExit("Expected the model repository on main.")
    if git("diff", "--cached", "--name-only"):
        raise SystemExit("Existing staged edits found. Finish those separately.")
    if git("rev-parse", "HEAD") != remote_head():
        raise SystemExit("Local and remote main differ. Reconcile before syncing.")
    subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT/"refresh.py")], check=True)
    # Update published records and indexes only. Never sweep arbitrary new files into Git.
    new = set(filter(None, git("ls-files", "-o", "--exclude-standard", "-z", "--", "analyses").split("\0")))
    cards = {p.relative_to(REPO).as_posix() for p in ROOT.glob("*/*/analysis.md")}
    allowed = cards | {"analyses/index.html", "analyses/README.md"}
    changed = set(filter(None, git("diff", "--name-only", "-z", "--", "analyses").split("\0")))
    other = (new | changed) - allowed
    if other:
        raise SystemExit("Review and commit additional files separately before syncing:\n" + "\n".join(sorted(other)))
    updates = sorted(new | changed)
    if updates:
        git("add", "--", *updates)
        git("diff", "--cached", "--check", "--", "analyses")
        print(git("commit", "-m", "Update analysis records and Persian catalogue", "--", *updates))
        git("push", "origin", "HEAD:refs/heads/main")
    if git("rev-parse", "HEAD") != remote_head():
        raise SystemExit("GitHub main could not be verified.")
    print("GitHub main matches this checkout:", git("rev-parse", "--short", "HEAD"))


if __name__ == "__main__":
    run()
