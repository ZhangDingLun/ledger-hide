#!/usr/bin/env bash
# Explicit local upload. Never force-push or overwrite a working directory.
set -euo pipefail
source_dir="$(cd "$(dirname "$0")/.." && pwd)"
remote=https://github.com/ZhangDingLun/ledger-hide.git
target="${1:-ledger-hide-remote-v0.2.1}"
[[ ! -e "$target" ]] || { echo "Refusing existing destination: $target" >&2; exit 2; }
git clone "$remote" "$target"
cd "$target"
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  branch=feat/ledger-h-v0.2.1
  git switch -c "$branch"
else
  branch=main
  git symbolic-ref HEAD refs/heads/main
fi
# Source release has been cleaned; still only copy known project paths.
for item in README.md pyproject.toml LICENSE .gitignore .github src scripts tests docs configs; do
  cp -a "$source_dir/$item" .
done
git add README.md pyproject.toml LICENSE .gitignore .github src scripts tests docs configs
git diff --cached --stat
git status --short
printf 'Inspect full staged diff in %s. Type PUSH to commit and push %s, otherwise abort: ' "$PWD" "$branch"
read -r confirmation
[[ "$confirmation" == PUSH ]] || { echo 'Aborted; staged files remain local.'; exit 2; }
git commit -m 'feat: reproducible LEDGER-H pilot v0.2.1 and admission audits'
git push -u origin "$branch"
printf 'Pushed %s\n' "$branch"
git rev-parse HEAD
git ls-remote origin "refs/heads/$branch"
