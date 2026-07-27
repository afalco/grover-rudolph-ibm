#!/usr/bin/env bash
#
# Unblock a git repository that Dropbox has jammed, and stop it happening again.
#
# Symptom: git or GitHub Desktop refuses every operation with
#   "Unable to create '.../.git/index.lock': File exists"
#   "Another git process seems to be running in this repository"
#
# Cause: Dropbox's file provider held .git files open while git was writing to
# them. Git left its lock files behind, and those locks are git's mutex -- every
# subsequent operation, from the terminal or from GitHub Desktop, refuses to
# start while they exist.
#
# This script removes the stale locks, checks the repository is intact, and then
# marks .git as ignored by Dropbox so the collision cannot recur. Marking .git
# ignored is safe: your code and data still sync, and once you push, GitHub is
# the real backup of the history anyway.
#
# QUIT GITHUB DESKTOP BEFORE RUNNING THIS. It polls the repository in the
# background and will recreate the locks underneath you.
#
#   chmod +x fix-dropbox-git.sh
#   ./fix-dropbox-git.sh
#
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1

echo "repository: $REPO"
echo

# --------------------------------------------------------------- sanity check
if [ ! -d .git ]; then
    echo "!! no .git directory here. Are you running this from the repo root?"
    exit 1
fi

# Only remove locks if no git process is genuinely running. A real concurrent
# git would make deleting these actively dangerous.
if pgrep -x git > /dev/null 2>&1; then
    echo "!! a git process is currently running:"
    pgrep -lx git
    echo "   Wait for it to finish, or quit GitHub Desktop, then run this again."
    exit 1
fi

if pgrep -f "GitHub Desktop" > /dev/null 2>&1; then
    echo "!! GitHub Desktop is still running. Quit it (Cmd-Q) and run this again,"
    echo "   otherwise it will recreate the locks while this script works."
    exit 1
fi

# ----------------------------------------------------------- remove the locks
echo "--- stale lock files"
found=0
while IFS= read -r lock; do
    found=1
    echo "    removing $lock"
    rm -f "$lock" || echo "      FAILED -- delete it by hand in Finder"
done < <(find .git -name "*.lock" -type f 2>/dev/null)
[ "$found" -eq 0 ] && echo "    none (already clean)"
echo

# ------------------------------------------------------- verify nothing broke
echo "--- integrity"
if git fsck --no-progress --no-dangling 2>&1 | grep -v "^$" | head -20; then
    :
fi
echo "    (no output above means the object database is intact)"
echo

echo "--- current state"
git status --short
echo
git log --oneline | head -5
echo

# ------------------------------------------------ stop Dropbox touching .git
echo "--- telling Dropbox to ignore .git"
# Dropbox has used two attribute names. Older builds read com.dropbox.ignored;
# newer File Provider builds read com.apple.fileprovider.ignore#P. Setting both
# is harmless and covers either.
for attr in "com.dropbox.ignored" "com.apple.fileprovider.ignore#P"; do
    if xattr -w "$attr" 1 "$REPO/.git" 2>/dev/null; then
        echo "    set $attr"
    else
        echo "    could not set $attr (may not apply to your Dropbox build)"
    fi
done
echo
echo "    verify with:  xattr -l '$REPO/.git'"
echo "    undo with:    xattr -d com.dropbox.ignored '$REPO/.git'"
echo

# ------------------------------------------------------------------ commit
echo "--- ready to commit"
echo "Run:"
echo "    git add -A"
echo "    git commit -m 'Diagnóstico de credenciales de IBM antes de gastar cuota'"
echo
echo "Then reopen GitHub Desktop. If it still looks stuck, remove the repository"
echo "from its sidebar (right-click > Remove, WITHOUT deleting files) and add it"
echo "again with File > Add Local Repository -- that clears its cached state."
