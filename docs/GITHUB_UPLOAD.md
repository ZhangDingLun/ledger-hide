# Publish the reviewed source

Target: https://github.com/ZhangDingLun/ledger-hide (public, default branch `main`). The current GitHub connection reported `pull=true`, `push=false`; remote upload and CI were not completed. Use a GitHub account with write access, authenticated locally (for example with GitHub CLI). Never paste a token into chat or put it in repository files.

## Upload from the reviewed archive

Unpack `ledger-hide-v0.2.1-reviewed.zip`, then from its parent directory:

```bash
bash ledger-hide/scripts/07_publish_github.sh
```

The script clones into a fresh directory, copies the reviewed allowlisted source, stages it, shows the diff, and stops unless you explicitly type `PUSH`. It uses a feature branch when the remote has history; for an empty remote it creates the initial `main` commit. It never force-pushes. If a branch is created, open a pull request and inspect GitHub Actions before merging. If GitHub reports 403, obtain write permission first.

Only code, public-facing docs, sample configs and tests are included; no datasets, private plan, local review, credentials, model weights, logs or adapters.
