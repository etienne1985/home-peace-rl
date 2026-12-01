"""Run 15 (2026-12-01): teacher chats (new12) on the 44 test cases not in run 14's 88, so the final test can use all 132.
Writes run13/chats_test15_extra_new12.jsonl, then run13/chats_test15_new12.jsonl = run 14's 88 + these 44."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import env13 as E, llm_api as L
L.setup(E.ROOT / "run13" / "api_spend.jsonl", 47.5)
have = {json.loads(l)["case"] for l in open(E.ROOT / "run13" / "chats_test14_new12.jsonl")}
cases = [c for c in E.load("test") if c.id not in have]; print(len(cases), "extra cases", flush=True)
extra = E.ROOT / "run13" / "chats_test15_extra_new12.jsonl"
eps = E.run(["new12"], cases, extra, seed="test")
(E.ROOT / "run13" / "chats_test15_new12.jsonl").write_text(open(E.ROOT / "run13" / "chats_test14_new12.jsonl").read() + open(extra).read())
print("spent", round(L.STATE["spent"], 3), flush=True)
