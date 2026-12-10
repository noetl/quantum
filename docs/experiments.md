# Experiments

Log of runs for this repository. The columns match the Experiments table on
the team hub: Date, Run, Description, Local, LB, Notes. The hub's
`progress.json` uses the field names `date`, `run_id`, `description`,
`local_score`, `lb_score`, and `notes` for the same cells.

The experiments table in this file is empty: no runs have been logged here yet.
This does not describe the Kaggle account. The repository has 12 Kaggle
submissions (submission 13, ref 59641366, main `817ad17`, local 8.9434x, public 8.96197, the new best public score of this repo's submissions; previous best: submission 12, ref 59539864, main `f186fd7`, local 8.6398x, public 8.63976; before that: submission 11, public 8.57023; before that: submission 9, ref 59417397, main `78ac785`, local 8.4553x, public 8.46819; previous best public score 8.29796, submission 8, ref 59414237, main `c7660c9`; submission 10, ref 59506528, main `a5edbc7`, local 8.4652x, public 8.46512, which does not beat submission 9; submission 11, ref 59534734, main `de477b2`, local 8.5702x, public 8.57023); the account best is 21.37712. See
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
