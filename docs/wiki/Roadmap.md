# Roadmap

The baseline is the playbook, the adapters, measured invsqrt arithmetic, and
the packaging gate. It is not an optimizer.

## Done in the baseline

- NoETL 5.3.2 local playbook with eleven shell steps and provenance. The literal CLI command is `tests/test_playbook_cli.py` and CI job `cli-default`.
- Import of an on-disk baseline by path and SHA-256, without copying it into git.
- Structural kickmix fixtures that cannot be marked verified.
- Invsqrt cost from kickmix counts, source labeled, leaderboard left null.
- Zip layout checks. Playbook refuses to package unverified tasks.
- Fetch script that does not download unless a person passes `--download`.
- CI workflow that installs `requirements-baseline.txt` and runs unittest.

## Next, in issue order

1. [Issue 8](https://github.com/noetl/quantum/issues/8). A person accepts the
   Kaggle rules and downloads `data/` on a machine that will not commit it.
   Record the real verifier entry point and the sample zip names.
2. [Issue 4](https://github.com/noetl/quantum/issues/4). Call that entry point.
   Set `competition_verified` only from it. Keep salt notes: a local salt is
   not the leaderboard salt.
3. [Issue 5](https://github.com/noetl/quantum/issues/5). A PASS JSON `score`
   from the official script is now the authoritative task cost (FR-004).
   FR-006, FR-007, and FR-008 were closed against `verifiers/` on 2026-12-02. The
   pipeline still copies the JSON score; the hub geometric mean is not
   `leaderboard_score` (hosted Kaggle metric, not local).
4. [Issue 7](https://github.com/noetl/quantum/issues/7). After verification
   can pass, let the package step call `vqcc.packaging` on the accepted files.
5. [Issue 9](https://github.com/noetl/quantum/issues/9). The optimization
   loop is in `playbooks/vqcc_optimize.yaml`. It starts from a verified
   baseline, rewrites one task, and keeps the candidate only when the
   official verifier accepts a strictly lower JSON score. A candidate is
   written when the charged weight or the qubit count drops. `tasks/*/generate.py`
   still refuses to write a circuit, because that path is "build a new
   circuit," not "rewrite a verified one."
6. [Issue 19](https://github.com/noetl/quantum/issues/19). The optimize step
   profiles the input and can factor a repeated clean AND or reuse a
   scratch id after a verified reset. Version 9 (run
   `20261113T015716Z-fea5b448`) retained invsqrt at Q 259 and left dqi and
   dfthcsos on the version 8 scores. Shared-control factoring and
   AND-uncompute applied 0 times. The next lever is dqi Toffoli reduction:
   find out why those transforms do not fire. See
   [Current work](Tutorial-07-Current-Work) and
   [Circuit structure](Circuit-Structure).
6. [Issue 3](https://github.com/noetl/quantum/issues/3). Original
   generators now exist for all three tasks (local ratios; their packages were submitted thirteen
   times from account `kadyapam`, refs 59333805, 59366385, 59381997, 59386615, 59396549, 59399693, 59403585, 59414237, 59417397, 59506528, 59534734, 59539864, 59641366, see
   [Status, Kaggle submissions](Status#kaggle-submissions)):
  invsqrt 11.0899x (round 3, PR #48, merged; 11.075x in PR #42; 6.9384x in PR #38), dfthcsos 5.0008x (frozen refit table G94: the (13,129,36) table with refitted weights, error_2 margin 0.06 mHa, local, merged in PR #72 (main `f186fd7`), submitted as Kaggle submission 12 (ref 59539864, public 8.63976)); before: 4.8810x (frozen compact (13,129,36) table at brot 8, error_2 margin 0.28 mHa, local, merged in PR #70 (main `de477b2`), submitted as Kaggle submission 11 (ref 59534734, public 8.57023)); before: 4.7037x (GPU-fit compact (13,129,44) table 13_Lm5_pol at brot 8, LMQ grid + hard-grid polish, merged in PR #64 (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819), error_2 margin 1.07 mHa; before: 4.4257x with the (14,129,44) table 14_Lm5, PR #60, merged (main `1153900`), submitted as Kaggle submission 7 (ref 59403585, public 8.06809), also in submission 8 (ref 59414237), error_2 margin 0.89 mHa; 4.4181x with the first R=14 table b6 (margin 0.54 mHa, not submitted); 3.9490x with the (16,129,44) table Lm5, PR #58, merged, submitted as Kaggle submission 6 (ref 59399693, public 7.76736); before PR #58: 3.8312x with table q2, PR #56, merged, submitted as submission 5; CPU-reproducible path 3.4215x; 1.8471x at brot 10, PR #50, merged; main before: 1.4588x in PR #47; 1.4131x in PR #46, 1.2932x in PR #43, 1.1994x in PR #40), dqi 12.8986x (Gu-style decoder, Q 1,819, T 472,048, merged in PR #74 (main `817ad17`), submitted as Kaggle submission 13 (ref 59641366, public 8.96197)); before: 11.6289x (Chien skip, Q 1,048, T 1,598,949, merged in PR #66 (main `a5edbc7`), submitted as Kaggle submission 10 (ref 59506528, public 8.46512)); before: 11.5883x (round 6, pmjb peak shave, Q 1,048, T 1,604,549, merged in PR #62 (main `c7660c9`), submitted as Kaggle submission 8 (ref 59414237, public 8.29796), also in submission 9 (ref 59417397)), 10.6517x (round 5, packed J-fraction, block-Moebius chunks, Q 1,084,
  T 1,631,621, PR #53, merged; 9.5070x in round 4, PR #49; 4.4959x in PR #45; 3.0038x in PR #41),
  geometric mean 8.9434x local with dqi 12.8986x (Gu-style, PR #74, main `817ad17`, Kaggle submission 13 (ref 59641366, public 8.96197)); 8.6398x local with dfthcsos 5.0008x (G94, PR #72, main `f186fd7`, Kaggle submission 12 (ref 59539864, public 8.63976)); 8.5702x local with dfthcsos 4.8810x (PR #70, main `de477b2`, Kaggle submission 11 (ref 59534734, public 8.57023)); 8.4652x local on main `a5edbc7` with the Chien-skip dqi (Kaggle submission 10 (ref 59506528, public 8.46512)); 8.4553x on main `78ac785` with the R=13 table 13_Lm5_pol 4.7037x and dqi round 6 (merged in PR #64 (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819)); 8.2853x on main `c7660c9` / submission 8
  with 14_Lm5 and dqi round 6 (PR #62, merged, submitted as Kaggle submission 8 (ref 59414237, public 8.29796)); 8.0558x with the R=14 table 14_Lm5 4.4257x (PR #60, merged, submitted as Kaggle submission 7 (ref 59403585, public 8.06809); 8.0512x with b6, not submitted); 7.7555x
  with the Lm5 table 3.9490x (PR #58, merged, submitted as Kaggle submission 6 (ref 59399693, public 7.76736)); before PR #58: 7.6776x on main from PR #56 until PR #58 (dfthcsos brot 8 q2 3.8312x, PR #56, merged; submitted as submission 5,
  public 7.68938); 7.3936x with the CPU path 3.4215x; 6.0202x before PR #56; 5.7963x before
  PR #53; 5.3578x before PR #50.
  See `STATE.md` and `tasks/*/README.md`.

  Later: the current dqi circuit is DQI-4 (PR #83), **13.005361x**, Q 1,819, T 468,172, sha256 `acadb164b07b4ed64a7d2d7abe0537461b29858dd90e07f3e9d7fefe65e53caf`. The 12.8986x figures record the circuit before it.

## Explicitly out of scope until someone asks

- Accepting competition rules, joining, or uploading a submission.
- Spending money or publishing a Kaggle notebook.
- Committing the dataset, `kickmix.so` from the Kaggle image, or a submission zip.
- Treating the paper's published reference counts (for example invsqrt
  `Q = 260`) as a result from this repository.
