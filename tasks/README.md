# Tasks

One directory per competition task. `invsqrt/generate.py` and `dqi/generate.py` are generators: each builds the circuit, runs
the official verifier and writes the circuit only if every run passes (otherwise it refuses and
writes nothing). `dfthcsos/generate.py` is still not a generator: it prints a
blocked or not-implemented message and writes no circuit.
Rewriting a verified baseline is `playbooks/vqcc_optimize.yaml`, not these
scripts. User story 2 says a task with no generator must not receive a
placeholder file.

| Directory | Deliverable | Cost, as far as the sources agree |
| --- | --- | --- |
| `invsqrt/` | `invsqrt.kmb` or `invsqrt.kmx` | `Q × (Toffoli + T/4)` |
| `dqi/` | `dqi.kmb` or `dqi.kmx` | `R(ε⁺) × Q² × T`; own generator, 2.37x the reference (see `dqi/README.md`) |
| `dfthcsos/` | `dfthcsos/angle_k_0..N` and `submission.npz` | `λ_eff × T × Q`, and `λ_eff` is disputed |

Full formulas, constraints, and the unconfirmed marks are in
[docs/brief.md](../docs/brief.md).
