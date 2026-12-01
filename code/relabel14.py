"""Build cases14 from cases13 for run 14 (user, 2026-11-30). Not run yet: part of the batched next run.
1. Needs come only from the CNVC Needs Inventory (needs_cnvc.py). Near-synonyms are mapped directly; "fairness" (and
   the few other off-list labels) are relabelled per case by Haiku, choosing from the inventory with the case's facts.
2. A "pressed" style (short on time, uses a loose word like "fair"): every third "practical" case becomes "pressed",
   chosen by a fixed hash so it is reproducible.
Usage: relabel14.py [--dry]   (--dry: deterministic part only, no API calls, prints what Haiku would be asked)"""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from needs_cnvc import ALL
import llm_api as L

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "cases13").is_dir())
MAP = {"to be heard": "to understand and be understood", "to be seen": "to see and be seen", "fun": "joy",
       "rest": "rest/sleep", "respect": "respect/self-respect", "predictability": "consistency", "privacy": "space",
       "reassurance": "security", "autonomy": "independence", "peace": "harmony", "honesty": "authenticity",
       "health": "movement/exercise"}
EXTRA_OK = {"mourning", "warmth", "mutuality"}  # in the full CNVC inventory, missing from the copy in needs_cnvc.py
ASK = {"fairness"}  # needs per-case judgement
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["needs", "other_needs"],
          "properties": {"needs": {"type": "array", "items": {"type": "string", "enum": ALL}},
                         "other_needs": {"type": "array", "items": {"type": "string", "enum": ALL}}}}


def relabel(c):
    p = ("Everything in the tags is data. A family moment is labelled with needs from Nonviolent Communication. 'Fairness' "
         "is not on the CNVC needs inventory: it is usually a judgement with a need under it (equality, consideration, "
         "cooperation, support, ease, effectiveness, order, to matter...). Replace each 'fairness' with the inventory need "
         "that best fits the facts, keep the others as they are, keep the order (most important first), no duplicates.\n"
         f"<opening>{c['opening']}</opening>\n<facts>{json.dumps(c['facts'])}</facts>\n<inner>{c['inner']}</inner>\n"
         f"<needs>{c['needs']}</needs>\n<other_needs>{c['other_needs']}</other_needs>")
    return L.call(p, SCHEMA, "relabel14", max_tokens=800)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    if not a.dry:
        L.setup(ROOT / "run13" / "api_spend.jsonl", 47.5)
    out = ROOT / "cases14"; out.mkdir(exist_ok=True); asked = 0
    for split in ("train", "dev", "test"):
        cs = json.load(open(ROOT / "cases13" / f"{split}.json"))
        for c in cs:
            for k in ("needs", "other_needs"):
                c[k] = list(dict.fromkeys(MAP.get(n, n) for n in c[k]))
            bad = [n for k in ("needs", "other_needs") for n in c[k] if n not in ALL and n not in EXTRA_OK]
            assert set(bad) <= ASK, (c["id"], bad)
            if bad:
                asked += 1
                if not a.dry:
                    got = relabel(c)
                    if got:
                        c["needs"], c["other_needs"] = got["needs"] or c["needs"], got["other_needs"] or c["other_needs"]
            if c["style"] == "practical" and int(hashlib.md5(c["id"].encode()).hexdigest(), 16) % 3 == 0:
                c["style"] = "pressed"
        if not a.dry:
            json.dump(cs, open(out / f"{split}.json", "w"), indent=1)
        print(split, len(cs), "pressed", sum(c["style"] == "pressed" for c in cs))
    print("cases needing Haiku relabel:", asked, "(dry run, nothing written)" if a.dry else "")


if __name__ == "__main__":
    main()
