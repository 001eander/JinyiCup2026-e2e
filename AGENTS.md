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

Take notes in `docs/note.md` for every experiment or iteration. Every model attempt and its results (local val metrics, public leaderboard scores, submission id) goes in `docs/note.md`. Record each trained or submitted variant there so later iterations can reuse the comparisons instead of re-running them.
