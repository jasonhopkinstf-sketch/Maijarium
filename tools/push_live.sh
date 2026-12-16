#!/usr/bin/env bash
# Push a batch's live/ folder to the branch live-<run id> every few seconds while the batch runs (0.3.0),
# so Maijel's Maijarium page can show the talks as they happen. Each push is one commit with no history
# (force-pushed over the last), so the branch stays small. The Run workflow deletes the branch when it ends;
# the same files are then kept with the results on the `results` branch.
#
#   LIVE_TOKEN=<token> tools/push_live.sh <live-folder> <branch> [--once]
#
# The token comes from the environment, never the command line, so it isn't shown in the logs.
set -uo pipefail
DIR="$1"; BRANCH="$2"; ONCE="${3:-}"
EVERY="${LIVE_EVERY:-10}"
if [ -n "${LIVE_URL:-}" ]; then
  URL="$LIVE_URL"   # tests push to a local repository
else
  : "${LIVE_TOKEN:?LIVE_TOKEN is not set}"
  : "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is not set}"
  URL="https://x-access-token:${LIVE_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
fi
export GIT_DIR; GIT_DIR="$(mktemp -d)/live.git"
git init -q --bare "$GIT_DIR"
export GIT_AUTHOR_NAME="github-actions[bot]" GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
last=""

push() {
  [ -f "$DIR/index.json" ] || return 0
  # only whole files: the engine writes each one to a .tmp name first, then renames it
  rm -f "$GIT_DIR/index"
  (cd "$DIR" && find . -maxdepth 1 -name '*.json' -print0 | GIT_WORK_TREE=. xargs -0 git add -f) || return 0
  tree=$(git write-tree) || return 0
  [ "$tree" = "$last" ] && return 0
  commit=$(echo "Live view of run ${BRANCH#live-}" | git commit-tree "$tree") || return 0
  if git push -q -f "$URL" "$commit:refs/heads/$BRANCH" 2>/dev/null; then
    last="$tree"
  else
    echo "live push failed; will try again" >&2
  fi
}

if [ "$ONCE" = "--once" ]; then push; exit 0; fi
while true; do
  push
  sleep "$EVERY"
done
