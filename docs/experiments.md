# Experiments

Log of runs for this repository. The columns match the Experiments table on
the team hub: Date, Run, Description, Local, LB, Notes. The hub's
`progress.json` uses the field names `date`, `run_id`, `description`,
`local_score`, `lb_score`, and `notes` for the same cells.

The experiments table in this file is empty: no runs have been logged here yet.
This does not describe the Kaggle account. The repository has 7 Kaggle
submissions (best repository submission: submission 7, ref 59403585, main `1153900`, local 8.0558x, public PUBLIC_SCORE_PENDING; previous best public score 7.76736, submission 6, ref 59399693, main `c027669`); the account best is 21.37712. See
[Status, Kaggle submissions](wiki/Status.md#kaggle-submissions). Do not invent
a Local or LB value. Leave the cell as `—` until a verifier run or the Kaggle leaderboard
returns a number.

Playbook runs write `runs/<id>/provenance.json` instead of appending a row
here. That file is git-ignored. `leaderboard_score` in those records is null
until a real leaderboard return exists.

Append a row with:

```bash
python3 scripts/log_experiment.py \
  --date 2026-11-05 \
  --run run-id \
  --description "what changed" \
  --notes "formula source, inputs, salt note"
```

Omit `--local` and `--lb` when you do not have those measurements.

| Date | Run | Description | Local | LB | Notes |
| --- | --- | --- | --- | --- | --- |
