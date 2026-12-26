#!/usr/bin/env bash
# One-shot: turn this folder into a git repo and push it to GitHub.
# Usage (from this folder, in Git Bash on Windows or any bash shell):
#   ./push.sh
#   ./push.sh https://github.com/<you>/<repo>.git
set -euo pipefail

REMOTE="${1:-https://github.com/mohamedElbaioumy-dev/steel-surface-defect-inspection.git}"
BRANCH="main"
MSG="Initial commit: steel surface defect inspection pipeline (SVM + ResNet-50)"

# --- sanity checks -----------------------------------------------------------
if [ ! -f README.md ] || [ ! -f gui_app.py ]; then
  echo "Run this from the project root (README.md and gui_app.py not found here)."
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  echo "git is not installed. Install Git for Windows and run this from Git Bash."
  exit 1
fi

if [ -z "$(git config --global user.name || true)" ]; then
  read -r -p "git user.name: " NAME
  git config --global user.name "$NAME"
fi

if [ -z "$(git config --global user.email || true)" ]; then
  read -r -p "git user.email: " EMAIL
  git config --global user.email "$EMAIL"
fi

# --- init and stage ----------------------------------------------------------
[ -d .git ] || git init
git branch -M "$BRANCH" 2>/dev/null || true
git add -A

# --- guard: nothing that must stay out --------------------------------------
BAD="$(git ls-files | grep -Ei '\.(zip|h5|keras|pth|pt|ckpt|onnx|pkl)$|^data/|NEU-DET/' | grep -v '^data/README.md$' || true)"
if [ -n "$BAD" ]; then
  echo "These files must NOT be committed:"
  echo "$BAD"
  echo
  echo "Unstaged everything. Check your .gitignore, then run this again."
  git reset >/dev/null
  exit 1
fi

# --- commit ------------------------------------------------------------------
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  git commit -m "$MSG" || echo "Nothing new to commit."
else
  git commit -m "$MSG"
fi

# --- remote ------------------------------------------------------------------
if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$REMOTE"
else
  git remote add origin "$REMOTE"
fi

# --- push --------------------------------------------------------------------
if ! git push -u origin "$BRANCH"; then
  echo
  echo "Push rejected. If you created the repo with a README or .gitignore, rebasing and retrying..."
  git pull --rebase origin "$BRANCH"
  git push -u origin "$BRANCH"
fi

echo
echo "Done. Repo: $REMOTE"
echo "Files pushed:"
git ls-files
