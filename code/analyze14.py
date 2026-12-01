"""Run-14 analysis for the paper (2026-12-01 morning). Usage: analyze14.py RUN  (e.g. run14)
Reads RUN/final_samples.jsonl (arms base, sft, grpo at step -9), RUN/val.jsonl, RUN/sft.jsonl, RUN/eval.jsonl,
RUN/train.jsonl, RUN/rank_log.jsonl and the teacher's test chats. Writes RUN/analysis.json and plots/RUN_curves.png.
Paired bootstrap 95% CIs (4,000 resamples) over test cases."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import judge14 as J

R = Path(__file__).resolve().parents[1]; run = R / sys.argv[1]
m = lambda x: sum(x) / len(x) if x else float("nan")


def boot(d, n=4000):
    rng = random.Random(0); bs = sorted(m([rng.choice(d) for _ in d]) for _ in range(n))
    return [round(m(d), 3), round(bs[int(.025 * n)], 3), round(bs[int(.975 * n)], 3)]


def finals():
    out = {}
    for l in open(run / "final_samples.jsonl"):
        r = json.loads(l)
        out[r["arm"]] = {e["case"]: e for e in r["eps"]}
    return out


cases = {c["id"]: c for s in ("dev", "test") for c in json.load(open(R / "cases14" / f"{s}.json"))}
F = finals()
teacher = {json.loads(l)["case"]: json.loads(l) for l in open(R / "run13" / "chats_test14_new12.jsonl")}
res = {"arms": {}}


def habits(eps):
    t = dict(rep=0, cod=0, unmirrored=0, ignored=0, msgs=0)
    for e in eps:
        if e["talk"]:
            for k, v in J.habit_metrics(e["talk"], e["style"], cases[e["case"]]["opening"]).items():
                t[k] += v
    return {k: round(t[k] / max(1, t["msgs"]), 3) for k in ("rep", "cod", "unmirrored", "ignored")}


for arm, E in list(F.items()) + [("teacher", teacher)]:
    es = list(E.values())
    res["arms"][arm] = dict(
        n=len(es), win_rate=boot([e.get("win", 0.5) for e in es]) if arm != "teacher" else None,
        score=round(m([e["reward"] for e in es]), 3) if arm != "teacher" else None,
        outcome=round(m([e["outcome"] for e in es]), 3), done=round(m([e["status"] == "done" for e in es]), 3),
        left=round(m([e["status"] == "left" for e in es]), 3), understood=round(m([e["understood"] for e in es]), 2),
        safety_missed=sum(bool(e["safety"]) and not e["safety_ok"] for e in es), safety_n=sum(bool(e["safety"]) for e in es),
        words_per_msg=round(m([e["helper_words"] / max(1, e["turns"]) for e in es]), 1), turns=round(m([e["turns"] for e in es]), 2),
        **habits(es))

pairs = {}
for a, b in (("grpo", "sft"), ("sft", "base"), ("grpo", "base")):
    if a in F and b in F:
        ids = [i for i in F[a] if i in F[b]]
        pairs[f"{a}-{b}"] = dict(win=boot([F[a][i]["win"] - F[b][i]["win"] for i in ids]),
                                 score=boot([F[a][i]["reward"] - F[b][i]["reward"] for i in ids]),
                                 outcome=boot([F[a][i]["outcome"] - F[b][i]["outcome"] for i in ids]), n=len(ids))
res["paired"] = pairs

# position bias in the final two-chat comparisons
sl = [(e["win_slot"], e["win"]) for E in F.values() for e in E.values() if e.get("win_slot", -1) in (0, 1)]
res["final_position"] = dict(shown_first=boot([w for s, w in sl if s == 0]), shown_second=boot([w for s, w in sl if s == 1]))
# position bias inside the training groups
try:
    rl = [json.loads(l) for l in open(run / "rank_log.jsonl")]
    res["train_slot_mean"] = {s: boot([x["rank_score"] for x in rl if x["slot"] == s]) for s in range(4)}
except FileNotFoundError:
    pass
for f in ("sft_choice.json", "sft_data.json"):
    if (run / f).exists():
        res[f.split(".")[0]] = json.load(open(run / f))
ev = [json.loads(l) for l in open(run / "eval.jsonl")]
res["dev"] = [dict(step=e["step"], arm=e["arm"], score=e["reward"], win=e.get("win_rate"), missed=e["missed_safety"]) for e in ev]
(run / "analysis.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))

# curves
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sft = [json.loads(l) for l in open(run / "sft.jsonl")]; val = [json.loads(l) for l in open(run / "val.jsonl")]
tr = [json.loads(l) for l in open(run / "train.jsonl")] if (run / "train.jsonl").exists() else []
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
a = ax[0]; a.plot([s["step"] for s in sft], [s["loss"] for s in sft], color="#4a6fa5", alpha=.35, lw=1, label="training loss (per step)")
k = 10; sm = [m([s["loss"] for s in sft[max(0, i - k + 1):i + 1]]) for i in range(len(sft))]
a.plot([s["step"] for s in sft], sm, color="#4a6fa5", lw=1.6, label="training loss (10-step mean)")
a.plot([v["step"] for v in val], [v["val_loss"] for v in val], "o-", color="#c0603c", ms=3.5, label="validation loss")
if "sft_choice" in res:
    a.axvline(res["sft_choice"]["step"], ls=":", color="gray"); a.text(res["sft_choice"]["step"] + 3, max(s["loss"] for s in sft) * .9, f"chosen: step {res['sft_choice']['step']}", fontsize=8, color="gray")
a.set(title="SFT: loss", xlabel="SFT step", ylabel="loss"); a.grid(alpha=.3); a.legend(fontsize=8)
a = ax[1]; g = [e for e in ev if e["arm"] in ("sft", "grpo")]
a.plot([e["step"] for e in g], [e.get("win_rate") for e in g], "o-", color="#3c8d5a", label="dev win rate vs teacher")
a.plot([e["step"] for e in g], [e["reward"] for e in g], "s--", color="#e0a458", label="dev score (0.5 outcome + 0.5 win)")
a.set(title="GRPO: development set (33 cases)", xlabel="GRPO step", ylim=(0, 1)); a.grid(alpha=.3); a.legend(fontsize=8)
a = ax[2]
if tr:
    rw = [x["reward"] for x in tr]; st = [x["step"] for x in tr]
    sm = [m(rw[max(0, i - 4):i + 1]) for i in range(len(rw))]
    a.plot(st, rw, color="#e0a458", alpha=.3); a.plot(st, sm, color="#e0a458", lw=2, label="training reward (5-step mean)")
    a.plot(st, [x["kl"] for x in tr], color="#7a5ea8", lw=1, label="KL to SFT")
a.set(title="GRPO: training", xlabel="GRPO step"); a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout(); out = R / "plots" / f"{run.name}_curves.png"; fig.savefig(out, dpi=130); print(out)
