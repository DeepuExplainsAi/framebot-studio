# Upstream tracking (internal)
Copy of the upstream video editor source (MIT OR Apache-2.0), rebranded. Not a git fork.
upstream_repo: storytold/filmcraft
base_commit: f7a40846
updated: 2026-12-12
Upstream at 2026-12-13 was at 6659f91bc (newer: not merged yet).
Update: `tools/update-from-upstream.sh`. It diffs base..upstream/main, applies it, rebrands changed files (`tools/rebrand.pl`), and bumps base_commit.
Then: grep for old names, push, wait for the Actions build, scan the wasm, copy to framebotai, deploy.
Keep LICENSE-*, NOTICE, OFL-* as they are.
