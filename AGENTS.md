---
description: Automatically commit and push changes to GitHub for the WhatsApp Panic Shield repository.
---

# Git & GitHub Workflow

- After completing any task that modifies files in this repository, stage and commit the changes in small logical commits and push to `origin/main` (`https://github.com/maddeladineshkumar/deepfake_analyzer.git`).
- Only skip committing or pushing when the user explicitly instructs not to (for example, "do not push").
- Before committing or pushing, run `git status` and confirm `.env`, API keys, secrets, and unintended files are not staged or included in the commits to be pushed. Never read, print, or commit `.env`.
- Never force-push (`--force` / `--force-with-lease`) or rewrite pushed history without explicit user confirmation.
- In your final response after pushing, briefly note the branch, commit range/hashes, and push status.
