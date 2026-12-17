"""R12 C36 b8 GPU falsification probe: screen -> quantization-aware sweep -> repo polish ->
repo lambda refit -> (loader J4/J5 + generate.py 3 salts).  Stops itself on the kill gates.

Everything is written under R12_OUT (default ~/scratch/dfth-r12-gpu): run.log, status.json, runs/.
R12_SMOKE=1 shrinks the screen and the sweep for an end-to-end test of the pipeline.
"""
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import r12fit as rf

ROOT = (Path.home() / "scratch/dfth-r12-gpu").resolve()
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))  # vqcc lives in the repo checkout and is not installed

from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_words as wm
from vqcc.dfthcsos_fit import FitModel, load_target

OUT = Path(os.environ.get("R12_OUT", str(ROOT))).expanduser().resolve()
SMOKE = os.environ.get("R12_SMOKE") == "1"
RUNS = OUT / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).resolve().parent
DATA = str(Path(os.environ["DATA"]).expanduser().resolve())
TIMEOUT_RC = 124  # returned by child() when it had to kill the process
FROZEN_G94_SHA = "e42d35ac54a2e69016a04e9ff1513b8c13b39d251421ce467a293aba9c026475"

# ---- kill gates / acceptance -------------------------------------------------------------------
GATE3_HOURS = 3.0
GATE3_SNAPPED_MAX = 21.5      # mHa, best rounded unpolished err2 at 3 h
GATE3_PRE_ROUND_MAX = 16.05   # mHa = sqrt(21.5^2 - 14.3^2): no rounding headroom above this
LAMBDA_MAX = 49.42            # lambda_eff after refit; above => projected ratio < 5.75x
FINAL_ERR2_MAX = 20.0         # mHa, polished + refit
PASS_ERR2_MAX = 19.95
EGAP_MIN = 3.9200
RATIO_MIN = 5.75
REF_COST = 3_355_599_588.3155
TQ_NOMINAL = 11_808_300       # measured R12 J4 T*Q, used for the projected ratio before pricing

SWEEP_END_H = 5.25            # no new GPU arms after this
PASS_EARLY_H = 2.0            # with a passing refit in hand, stop sweeping after this
if SMOKE:
    SWEEP_END_H, PASS_EARLY_H = 0.09, 0.0

T0 = time.time()
LOCK = threading.RLock()
CHILDREN = set()
SWEEP_INCOMPLETE = []  # reasons why the sweep could not run as planned
ST = {"stage": "init", "elapsed_h": 0.0, "best_pre_round_mHa": None, "best_snapped_mHa": None,
      "best_polished_mHa": None, "lambda_eff": None, "egap": None, "verdict": "RUNNING"}
CANDS = []  # snapped candidates: {name, path, snapped, polished, table, refit, ...}
STOP_SWEEP = threading.Event()
NO_MORE_ARMS = threading.Event()


def hours():
    return (time.time() - T0) / 3600.0


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{hours():5.2f}h] {msg}"
    with LOCK:
        with open(OUT / "run.log", "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)


def write_status(**kw):
    with LOCK:
        ST.update(kw)
        ST["elapsed_h"] = round(hours(), 3)
        tmp = OUT / "status.json.tmp"
        tmp.write_text(json.dumps(ST, indent=1) + "\n")
        os.replace(tmp, OUT / "status.json")


def fmt(v, nd=3):
    return "NA" if v is None else f"{v:.{nd}f}"


def best_line():
    with LOCK:
        log(f"BEST pre_round={fmt(ST['best_pre_round_mHa'])} snapped={fmt(ST['best_snapped_mHa'])} "
            f"polished={fmt(ST['best_polished_mHa'])} lambda_eff={fmt(ST['lambda_eff'], 4)} "
            f"egap={fmt(ST['egap'], 5)}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finish(verdict):
    with LOCK:
        write_status(stage="done", verdict=verdict)
        best_line()
        log(f"VERDICT {verdict}")
        for p in list(CHILDREN):
            if p.poll() is None:
                p.terminate()
        os._exit(1 if verdict.startswith(("ABORT", "ERROR")) else 0)


def on_term(signum, _frame):
    finish(f"TIMEOUT/TERMINATED (signal {signum}) before a final verdict")


def child(args, logname, threads, cwd=None, max_seconds=5400):
    env = dict(os.environ)
    env["DATA"] = DATA
    env["PYTHONPATH"] = os.pathsep.join([str(SRC)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[k] = str(threads)
    path = RUNS / logname
    with open(path, "w") as fh:
        p = subprocess.Popen([str(a) for a in args], stdout=fh, stderr=subprocess.STDOUT, env=env,
                             cwd=cwd)
        CHILDREN.add(p)
        try:
            rc = p.wait(timeout=max_seconds)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rc = TIMEOUT_RC
        finally:
            CHILDREN.discard(p)
    return rc, path.read_text(errors="replace")


def watchdog():
    last_beat = 0.0
    gate3_done = False
    while True:
        time.sleep(15)
        h = hours()
        if not gate3_done and h >= GATE3_HOURS:
            gate3_done = True
            with LOCK:
                s, p = ST["best_snapped_mHa"], ST["best_pre_round_mHa"]
            if s is None or s > GATE3_SNAPPED_MAX:
                finish(f"NO-GO: 3 h gate, best snapped (rounded, unpolished) err2 {fmt(s)} mHa "
                       f"> {GATE3_SNAPPED_MAX}")
            if p is None or p > GATE3_PRE_ROUND_MAX:
                finish(f"NO-GO: 3 h gate, best pre-round err2 {fmt(p)} mHa > "
                       f"{GATE3_PRE_ROUND_MAX}, no rounding headroom")
            log(f"GATE 3h passed: best snapped {fmt(s)} <= {GATE3_SNAPPED_MAX}, "
                f"best pre-round {fmt(p)} <= {GATE3_PRE_ROUND_MAX}")
        if time.time() - last_beat > 600:
            last_beat = time.time()
            write_status()
            best_line()


# ---- target and fitter -------------------------------------------------------------------------
_, _, M = load_target(DATA)
TREE = wm._build_inputs(DATA)[4]
G94 = dict(np.load(ROOT / "inputs/g94_copy.npz", allow_pickle=False))
W94 = G94["W"].astype(np.float64)
U94 = wm.words_to_vectors(G94["words"][76:], G94["tree_edges"], 8).reshape(13, 129, 76)
OFF94 = G94["H2_I"].astype(np.float64) - W94.sum(1)
FM = FitModel(M, 12, 129, 36)
PB = rf.Problem(cm.packed_target(FM), FM.M2, TREE, 8)
MU = 6e-6


def note_pre_round(e, lh2):
    if lh2 < 140.0:
        with LOCK:
            if ST["best_pre_round_mHa"] is None or e < ST["best_pre_round_mHa"]:
                write_status(best_pre_round_mHa=round(e, 4))


def save_snapped(name, xi, w):
    """Write the repo's stored table format and measure err2 from the stored bytes."""
    words2 = np.mod(xi.cpu().numpy().astype(np.int64), 256).reshape(-1, 75)
    u = wm.words_to_vectors(words2, TREE, 8).reshape(12, 129, 76)
    w64 = w.cpu().numpy()
    woff = cm.offsets_from(U94, W94, OFF94, u, w64)
    w32 = w64.astype(np.float32)
    path = RUNS / f"{name}_snap.npz"
    if path.exists():
        path = RUNS / f"{name}_snap_{int(time.time())}.npz"
    np.savez(path, words=np.concatenate([G94["words"][:76].astype(np.int64), words2]),
             tree_edges=np.asarray(TREE), W=w32,
             H2_I=(woff + w32.astype(np.float64).sum(1)).astype(np.float32), brot=np.asarray(8))
    z = np.load(path)
    us = wm.words_to_vectors(z["words"][76:], z["tree_edges"], 8).reshape(12, 129, 76)
    e = FM.err_mha(us, z["W"].astype(np.float64))
    log(f"  table {path.name} sha256 {sha(path)} snapped err2 {e:.4f} mHa")
    return path, e


def screen():
    write_status(stage="a_screen")
    steps, cap = (6, 30) if SMOKE else (250, 190)
    rows = []
    for g in range(13):
        keep = [i for i in range(13) if i != g]
        t = time.time()
        u, w, f = rf.lm(PB, "u", rf.t64(U94[keep]), rf.t64(W94[keep]), steps, mu=MU,
                        max_seconds=cap)
        lh2 = rf.lam_h2(w)
        obj = f + MU * lh2
        e = rf.mha(f)
        note_pre_round(e, lh2)
        rows.append({"drop": g, "err2": e, "lam_h2": lh2, "obj": obj, "u": u, "w": w})
        log(f"screen drop {g:2d}: err2 {e:7.3f} mHa lam_h2 {lh2:6.1f} penalised {1e6 * obj:9.2f} "
            f"({time.time() - t:.0f}s)")
    rows.sort(key=lambda x: x["obj"])
    log("screen ranking (penalised objective): " + str([x["drop"] for x in rows]))
    return rows[:2]


def continuous(top):
    write_status(stage="b_continuous")
    starts = []
    for row in top:
        name = f"d{row['drop']}"
        u, w, f = rf.lm(PB, "u", row["u"], row["w"], 10 if SMOKE else 500, mu=MU,
                        max_seconds=30 if SMOKE else 300)
        if row["drop"] == 3:
            s = np.load(ROOT / "inputs/a12_p0.npz")
            u33, w33 = rf.unit(rf.t64(s["U"])), rf.t64(s["w"])
            u3, w3, f3 = rf.lm(PB, "u", u33, w33, 5 if SMOKE else 300, mu=MU, max_seconds=200)
            log(f"  d3: own {rf.mha(f):.3f} mHa vs step-33 a12_p0 continued {rf.mha(f3):.3f} mHa")
            if SMOKE or f3 + MU * rf.lam_h2(w3) < f + MU * rf.lam_h2(w):
                u, w, f = u3, w3, f3
        e, lh2 = rf.mha(f), rf.lam_h2(w)
        note_pre_round(e, lh2)
        path = RUNS / f"{name}_cont.npz"
        np.savez(path, U=u.cpu().numpy(), w=w.cpu().numpy())
        log(f"continuous {name}: err2 {e:.4f} mHa lam_h2 {lh2:.1f}; {path.name} sha256 {sha(path)}")
        starts.append({"name": name, "u": u, "w": w, "obj": f + MU * lh2})
        best_line()
    starts.sort(key=lambda x: x["obj"])
    return starts


def arm(idx, start, cfg):
    name = (f"arm{idx:03d}_{start['name']}_{cfg['kind']}{cfg['stages']}x{cfg['steps']}_"
            f"{cfg.get('order', 'amp')}_nu{cfg['nu']:g}_tau{cfg['tau']:g}_mu{cfg['mu']:g}"
            + (f"_p{cfg['seed']}" if cfg.get("seed") else ""))
    write_status(stage=f"b_sweep {name}")
    log(f"arm {name}")
    t = time.time()
    u, w = start["u"], start["w"]
    mu = cfg["mu"]
    if cfg.get("seed"):
        gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
        du = torch.randn(u.shape, generator=gen, dtype=torch.float64).to(u.device)
        u = rf.unit(u + cfg["noise"] / math.sqrt(76) * du)
        u, w, _ = rf.lm(PB, "u", u, w, 120, mu=mu, max_seconds=120)
    nu = rf.nu_for_fraction(PB, u, w, cfg["nu"])
    if nu or mu != MU:
        u, w, f = rf.lm(PB, "u", u, w, 10 if SMOKE else 60, mu=mu, nu=nu, max_seconds=120)
        note_pre_round(rf.mha(f), rf.lam_h2(w))
        log(f"  pre-round {rf.mha(f):.4f} mHa lam_h2 {rf.lam_h2(w):.1f}")
    else:
        note_pre_round(PB.err(u, w), rf.lam_h2(w))
    xi, wq, f = rf.quantize(PB, u, w, unit_kind=cfg["kind"], stages=cfg["stages"],
                            steps=cfg["steps"], mu=mu, nu=nu, tau_max=cfg["tau"],
                            order=cfg.get("order", "amp"), log=log, abort_above=26.0,
                            deadline=time.time() + 1500)
    if xi is None:
        return None
    path, e = save_snapped(name, xi, wq)
    lh2 = rf.lam_h2(wq)
    log(f"  {name}: snapped {e:.4f} mHa lam_h2 {lh2:.1f} ({time.time() - t:.0f}s)")
    with LOCK:
        CANDS.append({"name": name, "path": path, "snapped": e, "lam_h2": lh2, "polished": None,
                      "state": "new", "cfg": dict(cfg), "start": start["name"]})
        if ST["best_snapped_mHa"] is None or e < ST["best_snapped_mHa"]:
            write_status(best_snapped_mHa=round(e, 4))
    best_line()
    return e


def sweep(starts):
    base = {"kind": "word", "steps": 4, "tau": 0.0, "mu": MU, "nu": 0.3, "order": "amp"}
    a, b = starts[0], starts[-1]
    queue = [
        (a, dict(base, stages=40, steps=6)),
        (a, dict(base, stages=120)),
        (b, dict(base, stages=120)),
        (a, dict(base, stages=120, order="desc")),
        (a, dict(base, stages=240, steps=3)),
        (a, dict(base, stages=120, nu=0.0)),
        (a, dict(base, stages=120, nu=1.5)),
        (a, dict(base, stages=120, tau=0.05)),
        (a, dict(base, stages=120, mu=4e-6)),
        (a, dict(base, stages=120, mu=9e-6)),
        (b, dict(base, stages=240, steps=3)),
        (a, dict(base, stages=480, steps=2)),
        (a, dict(base, stages=240, steps=6)),
        (a, dict(base, kind="row", stages=40, steps=15, nu=0.0)),  # step-33 control, ~23.76
    ]
    if SMOKE:
        queue = queue[:2]
    idx = 0
    arm_errors = 0
    rng = np.random.default_rng(1215)
    seed = 0
    while True:
        h = hours()
        with LOCK:
            have_pass = any(c.get("passing") for c in CANDS)
        if h >= SWEEP_END_H or (have_pass and h >= PASS_EARLY_H) or NO_MORE_ARMS.is_set():
            log(f"sweep finished after {idx} arms (elapsed {h:.2f} h, passing refit: {have_pass})")
            return
        if queue:
            start, cfg = queue.pop(0)
        elif SMOKE:
            time.sleep(10)
            continue
        else:  # multistart around the best finished arm
            with LOCK:
                word = sorted((c for c in CANDS if c["cfg"]["kind"] == "word"),
                              key=lambda c: c["snapped"])
            if not word:
                msg = f"no word-kind arm finished ({arm_errors} arm(s) raised), no multistart base"
                log(f"sweep finished after {idx} arms: {msg}")
                if arm_errors:
                    SWEEP_INCOMPLETE.append(msg)
                return
            best = word[0]
            seed += 1
            cfg = dict(best["cfg"])
            cfg.update(seed=seed, noise=float(rng.choice([0.01, 0.02, 0.04])),
                       nu=float(rng.choice([0.1, 0.3, 0.7, 1.5])),
                       stages=int(rng.choice([120, 180, 240, 320])),
                       steps=int(rng.choice([3, 4, 6])),
                       order=str(rng.choice(["amp", "amp", "desc"])))
            start = a if rng.random() < 0.7 else b
        idx += 1
        try:
            arm(idx, start, cfg)
        except Exception:
            arm_errors += 1
            log("  arm failed:\n" + traceback.format_exc())
            torch.cuda.empty_cache()
            time.sleep(5)


# ---- repo polish + repo lambda refit (CPU, background) -----------------------------------------
def run_refit(c, table, target_mha, tag, diagnostic):
    out = RUNS / f"{c['name']}_{tag}.npz"
    argv = ["--factorization", str(table), "--data-dir", DATA, "--out", str(out),
            "--threads", "4", "--err2-target", f"{target_mha:.4f}", "--egap-floor", "3.9200"]
    if diagnostic:  # err2 is over the script's 20 mHa CLI cap: raise the cap in memory only
        code = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/scripts']\n"
                "import dfthcsos_lambda_refit as L; L.OFFICIAL_ERROR_MHA = 100.0\n"
                "raise SystemExit(L.main(sys.argv[2:]))")
        cmd = [sys.executable, "-c", code, SRC] + argv
    else:
        cmd = [sys.executable, SRC / "scripts/dfthcsos_lambda_refit.py"] + argv
    rc, _ = child(cmd, f"{c['name']}_{tag}.log", threads=4)
    rep = out.with_suffix(".json")
    if rc != 0 or not rep.exists():
        log(f"  {tag} {c['name']}: no table written (rc {rc}), see runs/{c['name']}_{tag}.log")
        return None
    m = json.loads(rep.read_text())["output_metrics"]
    r = {"table": str(out), "err2": 1e3 * m["error_2"], "err1": 1e3 * m["error_1"],
         "egap": m["E_gap"], "lambda_eff": m["lambda_eff"], "diagnostic": diagnostic}
    log(f"  {tag} {c['name']}: err2 {r['err2']:.4f} mHa err1 {r['err1']:.3f} E_gap {r['egap']:.5f} "
        f"lambda_eff {r['lambda_eff']:.4f} projected {REF_COST / (r['lambda_eff'] * TQ_NOMINAL):.3f}x; "
        f"{out.name} sha256 {sha(out)}{' [diagnostic, over 20 mHa]' if diagnostic else ''}")
    return r


def polish_and_refit(c):
    log(f"polish {c['name']} (snapped {c['snapped']:.3f}) with the repo hard-grid polish, 10 rounds")
    out = RUNS / f"{c['name']}_pol.npz"
    t = time.time()
    rc, txt = child([sys.executable, SRC / "scripts/dfthcsos_grid_polish.py", c["path"], "--out", out,
                     "--rounds", "10", "--refit-steps", "10", "--grid-out",
                     RUNS / f"{c['name']}_polgrid.npz"], f"{c['name']}_pol.log", threads=8)
    rep = out.with_suffix(".json")
    if rc != 0 or not rep.exists():
        log(f"  polish {c['name']} FAILED rc {rc}: {txt[-800:]}")
        c["state"] = "failed"
        return
    m = json.loads(rep.read_text())["metrics"]
    e = 1e3 * m["error_2"]
    log(f"  polished {c['name']}: err2 {e:.4f} mHa (official evaluate) err1 {1e3 * m['error_1']:.3f} "
        f"E_gap {m['E_gap']:.5f} lambda_eff {m['lambda_eff']:.4f} before refit ({time.time() - t:.0f}s); "
        f"{out.name} sha256 {sha(out)}")
    with LOCK:
        c["polished"], c["table"], c["state"] = e, out, "polished"
        is_best = ST["best_polished_mHa"] is None or e < ST["best_polished_mHa"]
        if is_best:
            write_status(best_polished_mHa=round(e, 4))
    best_line()
    results = []
    if e <= FINAL_ERR2_MAX:
        targets = [e + 1e-4] + ([19.94] if e < 19.939 else [])
        for i, tg in enumerate(targets):
            r = run_refit(c, out, min(tg, FINAL_ERR2_MAX), "lamM" if i == 0 else "lamG", False)
            if r:
                results.append(r)
    elif is_best:
        r = run_refit(c, out, e + 0.21, "lamdiag", True)
        if r:
            results.append(r)
    if not results:
        return
    ok = [r for r in results if not r["diagnostic"] and r["err2"] <= PASS_ERR2_MAX
          and r["egap"] >= EGAP_MIN]
    best = min(ok or results, key=lambda r: r["lambda_eff"])
    with LOCK:
        c["refit"] = best
        c["passing"] = bool(ok) and best["lambda_eff"] <= LAMBDA_MAX
        cur = [x["refit"]["lambda_eff"] for x in CANDS if x.get("passing")]
        if (c["passing"] and best["lambda_eff"] <= min(cur)) or (is_best and not cur):
            write_status(lambda_eff=round(best["lambda_eff"], 4), egap=round(best["egap"], 5))
    best_line()
    # No kill here: other candidates may still pass. The lambda gate is applied in finalize().


def next_to_polish():
    with LOCK:
        new = sorted((c for c in CANDS if c["state"] == "new" and c["snapped"] <= GATE3_SNAPPED_MAX),
                     key=lambda c: c["snapped"])
        if not new:
            return None
        new[0]["state"] = "polishing"
        return new[0]


def polisher():
    while not STOP_SWEEP.is_set():
        c = next_to_polish()
        if c is None:
            time.sleep(10)
            continue
        try:
            polish_and_refit(c)
        except Exception:
            log("polisher failed:\n" + traceback.format_exc())
            c["state"] = "failed"


def finalize():
    write_status(stage="d_final")
    passing = sorted((c for c in CANDS if c.get("passing")), key=lambda c: c["refit"]["lambda_eff"])
    if not passing:
        if SWEEP_INCOMPLETE:
            finish(f"INCOMPLETE: {SWEEP_INCOMPLETE[0]}, and no PASS candidate; see run.log")
        lam_fail = [c for c in CANDS if c.get("refit") and not c["refit"]["diagnostic"]
                    and c["refit"]["err2"] <= PASS_ERR2_MAX and c["refit"]["egap"] >= EGAP_MIN
                    and c["refit"]["lambda_eff"] > LAMBDA_MAX]
        if lam_fail:
            c = min(lam_fail, key=lambda c: c["refit"]["lambda_eff"])
            finish(f"NO-GO: projected ratio < {RATIO_MIN}x, lambda_eff after refit "
                   f"{c['refit']['lambda_eff']:.4f} > {LAMBDA_MAX} ({c['name']})")
        refits = [c for c in CANDS if c.get("refit") and not c["refit"]["diagnostic"]]
        if refits:
            c = min(refits, key=lambda c: c["refit"]["err2"])
            r = c["refit"]
            finish(f"NO-GO: no PASS candidate; best polished+refit {c['name']} err2 {r['err2']:.4f} "
                   f"mHa, E_gap {r['egap']:.5f}, lambda_eff {r['lambda_eff']:.4f} "
                   f"(need err2 <= {PASS_ERR2_MAX}, E_gap >= {EGAP_MIN}, lambda_eff <= {LAMBDA_MAX})")
        finish(f"NO-GO: final polished+refit err2 > {FINAL_ERR2_MAX} mHa "
               f"(best polished {fmt(ST['best_polished_mHa'])} mHa)")
    c = passing[0]
    r = c["refit"]
    table = Path(r["table"])
    log(f"PASS candidate {c['name']}: {table.name} sha256 {sha(table)}; pricing J4/J5 loader")
    write_status(stage="d_loader", lambda_eff=round(r["lambda_eff"], 4), egap=round(r["egap"], 5))
    pj = RUNS / f"{c['name']}_loader.json"
    rc, txt = child([sys.executable, CODE / "price.py", table, pj], f"{c['name']}_loader.log", threads=1)
    if rc != 0 or not pj.exists():
        finish(f"INCOMPLETE: candidate {table.name} passes err2/E_gap/lambda but loader pricing failed")
    best_ratio = 0.0
    for row in json.loads(pj.read_text()):
        x = REF_COST / (r["lambda_eff"] * row["product"])
        best_ratio = max(best_ratio, x)
        log(f"  loader J={row['J']}: pass {row['toffoli_one_pass']} T {row['T']} Q {row['Q']} "
            f"T*Q {row['product']:.0f} -> {x:.4f}x at refit lambda_eff (before gauge)")
    write_status(stage="d_generate")
    log("generate.py, salts ',noetl-s1,noetl-s2', --kickmix installed (aarch64 build of kickmix 1.0.0)")
    # generate.py refuses an existing output, so every attempt gets its own path
    gen_out = RUNS / f"gen_{c['name']}_{time.strftime('%Y%m%dT%H%M%S')}_{time.time_ns()}"
    rc, txt = child([sys.executable, "tasks/dfthcsos/generate.py", "--factorization", table, "--brot", "8",
                     "--batch-size", "auto", "--ancillas", "auto", "--gauge", "global",
                     "--linloader-jobs", "16", "--kickmix", "installed", "--salts", ",noetl-s1,noetl-s2",
                     "--data-dir", DATA, "--out", gen_out],
                    f"{c['name']}_generate.log", threads=4, cwd=SRC)
    passes = re.findall(r"PASS score=([0-9.]+) lambda_eff=([0-9.]+) T=([0-9.]+) Q=(\d+)", txt)
    for s, lam, t_, q in passes:
        log(f"  generate PASS score {s} lambda_eff {lam} T {t_} Q {q} -> {REF_COST / float(s):.4f}x")
    if rc != 0 or len(passes) != 3:
        see = f"(rc {rc}, {len(passes)}/3 PASS); see runs/{c['name']}_generate.log"
        refused = re.search(r"^dfthcsos: refused\..*$", txt, re.M)
        if rc == TIMEOUT_RC:
            finish(f"INCOMPLETE: generate.py timed out on candidate {table.name} {see}")
        if refused:
            finish(f"INCOMPLETE: generate.py refused candidate {table.name}: {refused.group(0)} {see}")
        # Only a JSON result with a non-PASS status is the verifier's own rejection.
        if rc == 1 and re.search(r"^dfthcsos: FAIL \(verifier exit \d+, parse json_not_pass:", txt, re.M):
            finish(f"NO-GO: candidate {table.name} did not pass generate.py on all 3 salts {see}")
        finish(f"INCOMPLETE: generate.py crashed or gave no verifier verdict on candidate "
               f"{table.name} {see}")
    ratio = min(REF_COST / float(p[0]) for p in passes)
    if ratio < RATIO_MIN:
        finish(f"NO-GO: measured ratio {ratio:.4f}x < {RATIO_MIN}x ({table.name})")
    finish(f"PASS_CANDIDATE: {table.name} sha256 {sha(table)} err2 {r['err2']:.4f} mHa E_gap "
           f"{r['egap']:.5f} ratio {ratio:.4f}x, 3/3 salts PASS on aarch64 kickmix (dev verify; "
           f"official_full re-run with the x86 kickmix on MS-A2 still required)")


def main():
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    write_status()
    log(f"start pid {os.getpid()} torch {torch.__version__} device {rf.DEV} "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback'} smoke={SMOKE}")
    log(f"g94_copy.npz sha256 {sha(ROOT / 'inputs/g94_copy.npz')}")
    if sha(ROOT / "inputs/g94_copy.npz") != FROZEN_G94_SHA:
        finish("ABORT: g94_copy.npz does not match the frozen sha256")
    if not np.array_equal(G94["tree_edges"], TREE):
        finish("ABORT: G94 tree is not the official tree")
    s = np.load(ROOT / "inputs/a12_p0.npz")
    eg, er = PB.err(rf.unit(rf.t64(s["U"])), rf.t64(s["w"])), FM.err_mha(s["U"], s["w"])
    log(f"parity check a12_p0: gpu err2 {eg:.6f} mHa, repo err2 {er:.6f} mHa (step 33: 13.909)")
    if abs(eg - er) > 1e-4:
        finish("ABORT: GPU objective does not match the repo objective")
    try:
        smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip().replace("\n", " | ")
    except FileNotFoundError:
        smi = "nvidia-smi not found"
    log(f"nvidia-smi compute apps: {smi}")
    threading.Thread(target=watchdog, daemon=True).start()
    top = screen()
    starts = continuous(top)
    pol = threading.Thread(target=polisher, daemon=True)
    pol.start()
    sweep(starts)
    write_status(stage="c_polish_drain")
    STOP_SWEEP.set()
    pol.join()
    # polish the best few snapped tables that have not been polished yet
    for _ in range(1 if SMOKE else 3):
        with LOCK:
            have_pass = any(c.get("passing") for c in CANDS)
        if have_pass or hours() > 6.75:
            break
        c = next_to_polish()
        if c is None:
            break
        polish_and_refit(c)
    finalize()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("driver crashed:\n" + traceback.format_exc())
        finish("ERROR: driver crashed, see run.log")
