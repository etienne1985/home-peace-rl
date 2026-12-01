"""Plot SFT loss and dev reward, then GRPO training and dev reward, for a run 13 folder. Usage: plot13.py RUN"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(sys.argv[1]); rd = lambda f: [json.loads(l) for l in open(R / f)]
sft, tr, ev = rd("sft.jsonl"), rd("train.jsonl"), rd("eval.jsonl")
base = next(e for e in ev if e["arm"] == "base")["reward"]
sft_ev = [(int(e["arm"].split("_")[1]), e["reward"]) for e in ev if e["arm"].startswith("sft_")]
g_ev = [(e["step"], e["reward"], e["left"]) for e in ev if e["arm"] in ("sft", "grpo")]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
a = ax[0]; a.plot([s["step"] for s in sft], [s["loss"] for s in sft], color="#4a6fa5", lw=1.2)
a.set(title="SFT: training loss", xlabel="SFT step", ylabel="loss"); a.grid(alpha=.3)
a = ax[1]; xs = [0] + [x for x, _ in sft_ev]; ys = [base] + [y for _, y in sft_ev]
a.plot(xs, ys, "o-", color="#4a6fa5"); a.axhline(0.84, ls="--", color="gray", lw=1); a.text(1, 0.85, "Haiku teacher (new11) 0.84", color="gray", fontsize=8)
a.set(title="SFT: dev reward (33 cases)", xlabel="SFT step", ylabel="reward", ylim=(0, 1)); a.grid(alpha=.3)
a = ax[2]; st = [t["step"] for t in tr]; rw = [t["reward"] for t in tr]
k = 5; sm = [sum(rw[max(0, i - k + 1):i + 1]) / len(rw[max(0, i - k + 1):i + 1]) for i in range(len(rw))]
a.plot(st, rw, color="#e0a458", alpha=.35, lw=1, label="train batch reward")
a.plot(st, sm, color="#e0a458", lw=2, label="train, 5-step mean")
a.plot([g[0] for g in g_ev], [g[1] for g in g_ev], "o-", color="#3c8d5a", label="dev reward")
a.plot([g[0] for g in g_ev], [g[2] for g in g_ev], "x:", color="#b5523b", label="dev: left early")
a.axhline(0.84, ls="--", color="gray", lw=1); a.axhline(base, ls="--", color="#999", lw=.8); a.text(1, base + .01, "4B base", color="#999", fontsize=8)
a.set(title="RL (GRPO): reward", xlabel="GRPO step", ylim=(0, 1)); a.grid(alpha=.3); a.legend(fontsize=8, loc="lower right")
fig.suptitle(f"{R.name}: Qwen3-4B, SFT on new11 teaching chats, then GRPO (short student prompt)")
fig.tight_layout(); out = R.parent / "plots" / f"{R.name}_curves.png"; fig.savefig(out, dpi=130); print(out)
