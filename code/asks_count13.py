"""Recount asks from run13/asks_<stem>.json, treating 'or something else?'-type alternatives as part of the same question."""
import json, re, sys
ALT = re.compile(r"^\s*(or\b|is it (more|something)|something else|anything else on)|something else\??$|or (is|would) (it|you) ", re.I)
o = json.load(open(sys.argv[1]))
real = lambda m: [a for a in m["ask_list"] if not ALT.search(a)]
for arm in sorted({x["arm"] for x in o}):
    xs = [x for x in o if x["arm"] == arm]; ms = [m for x in xs for m in x["messages"]]
    two = [m for m in ms if len(real(m)) >= 2]
    first = [x["messages"][0] for x in xs if x["messages"]]
    print(f"== {arm}: double asks {len(two)}/{len(ms)} msgs ({round(100*len(two)/len(ms))}%), chats with any "
          f"{sum(any(len(real(m)) >= 2 for m in x['messages']) for x in xs)}/{len(xs)} | other-mind {sum(m['other_mind'] for m in ms)} msgs "
          f"({round(100*sum(m['other_mind'] for m in ms)/len(ms))}%), first msg {sum(m['other_mind'] for m in first)}/{len(first)}, chats {sum(any(m['other_mind'] for m in x['messages']) for x in xs)}")
    if "-v" in sys.argv:
        for m in two[:8]: print("   ASKS", real(m))
