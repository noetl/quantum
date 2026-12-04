# Tasks

One directory per competition task. `invsqrt/generate.py` and `dqi/generate.py` are generators: each builds the circuit, runs
the official verifier and writes the circuit only if every run passes (otherwise it refuses and
writes nothing). `dfthcsos/generate.py` is a generator too (the `ANGLE_k` family plus
`submission.npz`, original loaders).
Rewriting a verified baseline is `playbooks/vqcc_optimize.yaml`, not these
scripts. User story 2 says a task with no generator must not receive a
placeholder file.

| Directory | Deliverable | Cost, as far as the sources agree |
| --- | --- | --- |
| `invsqrt/` | `invsqrt.kmb` or `invsqrt.kmx` | `Q × (Toffoli + T/4)` |
| `dqi/` | `dqi.kmb` or `dqi.kmx` | `R(ε⁺) × Q² × T`; own generator, 4.496x the reference (round 3b, local) (see `dqi/README.md`) |
| `dfthcsos/` | `dfthcsos/angle_k_0..N` and `submission.npz` | `λ_eff × T × Q`; own generator + Codex's quantizer, 1.1994x the reference (1.05x on the baseline words) (see `dfthcsos/README.md`) |

Full formulas, constraints, and the unconfirmed marks are in
[docs/brief.md](../docs/brief.md).
