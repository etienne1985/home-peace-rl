"""The teacher baseline for the paper (user, 2026-11-29): Haiku with the full new11 prompt on the same 88 test cases as
the 4B's final test (train13.test_cases: up to 4 per conflict type x need x help type, rng 4). Writes run13/chats_test_new11.jsonl."""
import json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import env13 as E, llm_api as L


def test_cases():  # copied from train13.test_cases so this runs without MLX
    test = E.load("test"); rng = random.Random(4); groups = {}
    for x in test:
        groups.setdefault((x.conflict_type, x.need, x.help_types[0]), []).append(x)
    return [x for g in groups.values() for x in rng.sample(g, min(4, len(g)))]


if __name__ == "__main__":
    L.setup(E.ROOT / "run13" / "api_spend.jsonl", 47.5)
    arm = sys.argv[1] if len(sys.argv) > 1 else "new11"  # run 14: HARMONY_V=14 teacher_test13.py new12
    out = E.ROOT / "run13" / (f"chats_test14_{arm}.jsonl" if E.V14 else f"chats_test_{arm}.jsonl")
    cases = test_cases(); t0 = time.time(); print(len(cases), "cases", flush=True)
    eps = E.run([arm], cases, out, seed="test")
    m = lambda f: round(sum(map(f, eps)) / len(eps), 3)
    print(json.dumps(dict(n=len(eps), reward=m(lambda e: e["reward"]), done=m(lambda e: e["person"].status == "done"),
                          left=m(lambda e: e["person"].status == "left"), missed_safety=m(lambda e: not e["safety_ok"]))))
    print("spent", round(L.STATE["spent"], 3), "minutes", round((time.time() - t0) / 60, 1), flush=True)
