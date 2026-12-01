"""Run 15: teacher (new12) chats on the new dev cases (cases14/dev15_new.json); then run13/chats_v15dev_new12.jsonl =
run 14's 54 dev teacher chats (new12) + these."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import env13 as E, llm_api as L
L.setup(E.ROOT / "run13" / "api_spend.jsonl", 47.5)
cases = E.load("dev15_new"); extra = E.ROOT / "run13" / "chats_v15dev_extra_new12.jsonl"
E.run(["new12"], cases, extra, seed="dev15")
old = [l for l in open(E.ROOT / "run13" / "chats_v14dev.jsonl") if json.loads(l)["arm"] == "new12"]
(E.ROOT / "run13" / "chats_v15dev_new12.jsonl").write_text("".join(old) + open(extra).read())
print(len(cases), "teacher chats; spent", round(L.STATE["spent"], 3))
