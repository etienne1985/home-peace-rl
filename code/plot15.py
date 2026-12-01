import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, sys
R = sys.argv[1]; out = sys.argv[2]
tr = [json.loads(l) for l in open(f"{R}/train.jsonl")]
ev = [json.loads(l) for l in open(f"{R}/eval.jsonl")]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
st = [t["step"] for t in tr]; rw = [t["reward"] for t in tr]
ma = [sum(rw[max(0, i - 4):i + 1]) / len(rw[max(0, i - 4):i + 1]) for i in range(len(rw))]
ax[0].plot(st, rw, color="#999", lw=1, label="per step"); ax[0].plot(st, ma, color="#1f4e8c", lw=2, label="5-step mean")
ax[0].set_title("GRPO training reward"); ax[0].set_xlabel("step"); ax[0].legend(frameon=False, fontsize=8)
ax[1].plot(st, [t["kl"] for t in tr], color="#1f4e8c", lw=2); ax[1].set_title("KL to SFT"); ax[1].set_xlabel("step")
es = [e["step"] for e in ev]
ax[2].plot(es, [e["reward"] for e in ev], "o-", color="#1f4e8c", label="dev score")
ax[2].plot(es, [e["win_rate"] for e in ev], "s-", color="#c0504d", label="dev win rate")
ax[2].axvline(20, ls="--", color="#555", lw=1); ax[2].text(20.5, 0.12, "selected", fontsize=8)
ax[2].set_title("Development (33 cases; step 0 = SFT)"); ax[2].set_xlabel("step"); ax[2].legend(frameon=False, fontsize=8)
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(out, dpi=200)
