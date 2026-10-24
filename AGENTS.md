# AGENTS.md

## Agent skills

### BigQuant AIStudio

Operating the cloud IDE container (terminal, file reads, long tasks, submission): see `.agents/skills/bigquant-aistudio/`.

### Issue tracker

Issues live in GitHub Issues, managed via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.

### Experiment log

Record every experiment or iteration in a dedicated `docs/experiments/` page, using `_template.md`. The run JSON is the source of truth for configuration and results; preserve its path/hash, code commit, intervals, seeds, artifacts, metrics and negative conclusions. Record every public submission and its submission id, commit and scores in `docs/submissions.md`. Keep `docs/note.md` as a short human-readable index of metric conventions, current best, recent candidates, cross-experiment conclusions and links only. Use `configs/experiments/` for experiment configs; root `config.json` remains the default submission config.
