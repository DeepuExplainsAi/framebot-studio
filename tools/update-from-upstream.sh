#!/bin/sh
# Pull new upstream work into this rebranded copy (no fork). Usage: tools/update-from-upstream.sh
set -e
UP=https://github.com/storytold/filmcraft.git
BASE=$(sed -n 's/^base_commit: *//p' UPSTREAM.md)
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream $UP
git fetch upstream main
NEW=$(git rev-parse upstream/main)
[ "$BASE" = "$NEW" ] && { echo "already at $BASE"; exit 0; }
git diff $BASE $NEW -- . ':!docs' ':!packaging' ':!.github' > /tmp/upstream.patch
git apply --3way --whitespace=nowarn /tmp/upstream.patch || echo "CONFLICTS: resolve by hand (rebranded lines)"
git diff --name-only HEAD | xargs -r perl -pi tools/rebrand.pl
sed -i "s/^base_commit: .*/base_commit: $NEW/; s/^updated: .*/updated: $(date +%F)/" UPSTREAM.md
echo "Now: grep for old names, push, wait for the Actions build, scan the wasm, deploy. See UPSTREAM.md."
