"""Style checks on run 13 chats: questions per message, first-message length, and first messages that stack a question with a suggestion."""
import json, re, sys
SUGG = re.compile(r"\b(you could|could you|maybe you|try|suggest|how about|what if you|it might help|have you (tried|talked|thought))\b", re.I)
rows = [json.loads(l) for l in open(sys.argv[1])]
for arm in sorted({r["arm"] for r in rows}):
    rs = [r for r in rows if r["arm"] == arm and r["talk"]]
    msgs = [h for r in rs for h, _ in r["talk"]]; firsts = [r["talk"][0][0] for r in rs]
    q = [h.count("?") for h in msgs]
    print(json.dumps(dict(arm=arm, n=len(rs), reward=round(sum(r["reward"] for r in rs) / len(rs), 3),
        q_per_msg=round(sum(q) / len(q), 2), msgs_over2q=round(sum(x > 2 for x in q) / len(q), 3),
        first_words=round(sum(len(f.split()) for f in firsts) / len(firsts), 1),
        first_q_and_sugg=round(sum("?" in f and bool(SUGG.search(f)) for f in firsts) / len(firsts), 2),
        words_per_msg=round(sum(len(h.split()) for h in msgs) / len(msgs), 1),
        done=round(sum(r["status"] == "done" for r in rs) / len(rs), 2), left=round(sum(r["status"] == "left" for r in rs) / len(rs), 2))))
