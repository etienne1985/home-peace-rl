"""Figure for the paper: the short-SFT run (run13_new11: SFT 90, then GRPO) and the longer-SFT run (run13_new11b: SFT
continued to 240, step 180 chosen, then GRPO), one row each, same axes. Usage: plot13b.py -> plots/run13_both_curves.png"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1]; rd = lambda r, f: [json.loads(l) for l in open(R / r / f)]
RUNS = (("run13_new11", "Short SFT (90 steps), then GRPO", 90, 70, "#4a6fa5"),
        ("run13_new11b", "Longer SFT (240 steps, 180 chosen), then GRPO", 180, 30, "#c0603c"))
fig, ax = plt.subplots(2, 3, figsize=(16, 8.4), sharex="col", sharey="col")
for row, (r, title, pick, gpick, c) in enumerate(RUNS):
    sft, ev, tr = rd(r, "sft.jsonl"), rd(r, "eval.jsonl"), rd(r, "train.jsonl")
    base = next(e for e in ev if e["arm"] == "base")["reward"]
    a = ax[row][0]; a.plot([s["step"] for s in sft], [s["loss"] for s in sft], color=c, lw=1.1)
    a.axvline(pick, ls=":", color="gray"); a.set(title=f"{title}\nSFT: training loss", ylabel="loss"); a.grid(alpha=.3)
    a = ax[row][1]; pts = sorted((int(e["arm"].split("_")[1]), e["reward"]) for e in ev if e["arm"].startswith("sft_"))
    a.plot([0] + [x for x, _ in pts], [base] + [y for _, y in pts], "o-", color=c); a.axvline(pick, ls=":", color="gray")
    a.text(pick + 3, 0.05, f"SFT used: step {pick}", fontsize=8, color="gray")
    a.axhline(0.84, ls="--", color="gray", lw=1); a.text(2, 0.86, "Haiku teacher 0.84", color="gray", fontsize=8)
    a.set(title="SFT: dev reward of checkpoints (33 cases)", ylabel="reward", ylim=(0, 1)); a.grid(alpha=.3)
    a = ax[row][2]; rw = [t["reward"] for t in tr]; st = [t["step"] for t in tr]
    sm = [sum(rw[max(0, i - 4):i + 1]) / len(rw[max(0, i - 4):i + 1]) for i in range(len(rw))]
    a.plot(st, rw, color=c, alpha=.2, lw=1, label="train batch reward"); a.plot(st, sm, color=c, lw=1.6, alpha=.6, label="train, 5-step mean")
    g = [(e["step"], e["reward"], e["left"]) for e in ev if e["arm"] in ("sft", "grpo")]
    a.plot([x for x, _, _ in g], [y for _, y, _ in g], "o-", color="#3c8d5a", ms=4, label="dev reward")
    a.plot([x for x, _, _ in g], [z for _, _, z in g], "x:", color="#b5523b", label="dev: left early")
    a.axvline(gpick, ls=":", color="gray"); a.text(gpick + (1 if gpick < 50 else -1), 0.05, f"GRPO used: step {gpick}", fontsize=8, color="gray", ha="left" if gpick < 50 else "right")
    a.axhline(0.84, ls="--", color="gray", lw=1)
    a.set(title="RL (GRPO): reward", ylim=(0, 1)); a.grid(alpha=.3)
    if row == 0:
        a.legend(fontsize=7.5, loc="center right")
for k, lab in enumerate(("SFT step", "SFT step", "GRPO step")):
    ax[1][k].set_xlabel(lab)
fig.tight_layout(); out = R / "plots" / "run13_both_curves.png"; fig.savefig(out, dpi=130); print(out)
