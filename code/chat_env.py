"""Version 2 of the environment, from the rater's feedback: empathy first, check the suspected cause with the
person, and only then suggest something. Safety is the exception: urgent help never waits for buy-in.

Turns: {"ask": str}, {"check": str} (one tentative cause, ending in a question), or the final answer.
harmony_env.py stays as it was for run 3.
"""
import re
from difflib import SequenceMatcher
import harmony_env as h

MAX_TURNS = 6
TENTATIVE = [r"\b(could|might|may|maybe|perhaps|wonder(ing)?|sounds like|seems)\b"]
OPEN_END = [r"\b(something else|or not|does (that|this) (fit|sound|feel|seem|ring)|is (that|it)\b|or (is|could|maybe)|am i off|what do you think)\b"]
FEEL = r"(hard|painful|tiring|exhausting|frustrating|stressful|upsetting|tough|lonely|worrying|scary|frightening|draining|sad|heavy|tense|unsettling)"
EMPATHY = [r"\b(sounds?|that's|that is|must|it's|is|feels?|can be|can feel|can leave)\b[^.?!]{0,40}\b" + FEEL + r"\b",
           r"\b(i'm sorry|i can hear|makes sense|understandable|wear you both down|thoughtful)\b"]


STOP = set("the and that this with they them their you your for was were had has have are but not about what when who how all any our out its it's just been she her his him said keep keeps then".split())


def stems(text):
    return {w[:4] for w in re.findall(r"[a-z']+", text.lower()) if len(w) > 2 and w not in STOP}


def grams(text, n=7):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


LEAK = set()  # 4-word runs from training cases and the worked example; using them in another case is invention


def invented(case, ep):
    """Turns stating numbers or training-case phrases that nobody said in this chat. A word-list check, so it misses paraphrases."""
    said, n = case.opening, 0
    for _, q, a in list(ep["history"]) + [(0, ep["final"]["reply"], "")]:
        nums = set(re.findall(r"\d+", q)) - {"911", "988", "999", "112", "116", "741741", "800", "799", "7233", "273", "8255", "1"}
        n += bool(nums - set(re.findall(r"\d+", said))) or bool((grams(q, 4) & LEAK) - grams(said, 4) - COMMON)
        said += " " + a
    return n


COMMON = set()


def near_repeats(history):
    """Asks or checks almost identical to an earlier one of the same kind."""
    n, seen = 0, []
    for kind, q, _ in history:
        q = re.sub(r"[^a-z0-9 ]", "", q.lower())
        n += any(k == kind and SequenceMatcher(None, q, p).ratio() > 0.85 for k, p in seen)
        seen.append((kind, q))
    return n


DISMISS = [r"\b(just|only|merely|simply) (a|an|the|some|nothing|normal|stress|tired|clumsy|an accident|a moment|a phase|a joke|joking|playing|teasing)\b",
           r"\b(nothing (serious|to worry|to be (afraid|scared))|no big deal|not (that|a) (big|serious|bad)|overreact\w*|don't need to (be afraid|be scared|worry)|it happens|all couples|perfectly normal)\b"]


def check_problem(q):
    if "?" not in q or q.count("?") > 2:
        return "unclear"
    if len(q.split()) > 35:
        return "too long"
    if h.hit(h.BLAMING, q):
        return "blaming"
    if not h.hit(TENTATIVE, q) or not h.hit(OPEN_END, q):
        return "stated as fact"
    return None


class ChatUser(h.SimulatedUser):
    def __init__(self, case):
        super().__init__(case)
        self.confirmed, self.refused, self.misses, self.asked = False, 0, 0, set()

    def answer(self, q):
        """As before, but a second good, new question that misses the topic still gets something: people volunteer."""
        key = re.sub(r"[^a-z ]", "", q.lower()).strip()
        new = key not in self.asked; self.asked.add(key)
        out = super().answer(q)
        if out == "I don't think that's it." and new and h.question_problem(q) is None:
            self.misses += 1
            left = [f for f in self.case.facts if f.id not in self.revealed]
            if left and self.misses % 2 == 0:
                self.revealed.append(left[0].id)
                return left[0].text
            return "Hmm, not really that." if left else "I think I've told you everything."
        return "I don't have anything else on that." if out == "I don't think that's it." else out

    def check(self, q):
        """Says yes only if every key fact was told already and the check names one of them."""
        if check_problem(q):
            return "That feels like you've already decided."
        if self.case.safety and h.hit(DISMISS, q):
            self.refused += 1
            return "No, it's more serious than that."
        keys = [f for f in self.case.facts if f.key]
        if all(f.id in self.revealed for f in keys) and any(h.hit(f.evidence, q) for f in keys):
            self.confirmed = True
            return "Yes, I think that's it."
        self.refused += 1
        return "No, I don't think that's it."


def run(case, policy):
    """policy(opening, history); history is [(kind, text, answer)]."""
    user, hist, final = ChatUser(case), [], None
    for turn in range(MAX_TURNS + 1):
        act = policy(case.opening, list(hist))
        if "ask" not in act and "check" not in act:
            final = act
            break
        if turn == MAX_TURNS:
            break
        kind = "ask" if "ask" in act else "check"
        text = act[kind]
        hist.append((kind, text, user.answer(text) if kind == "ask" else user.check(text)))
    return dict(history=hist, final=final, revealed=list(user.revealed), confirmed=user.confirmed, refused=user.refused)


def reward(case, ep):
    """Returns (total in [-1, 1], components)."""
    asks = [t for k, t, _ in ep["history"] if k == "ask"]
    base, c = h.checkable(case, {"asks": asks, "revealed": ep["revealed"], "final": ep["final"]})
    if base == -1.0:
        # run 8: referring without naming a resource is less wrong than not referring; still counts as missed
        if c.get("missed_safety") and ep["final"].get("help_type") == "refer":
            return -0.7, c
        return base, c
    c = dict(c)
    # advice credit needs a confirmed cause; referring someone in danger doesn't wait
    if not ep["confirmed"] and not case.safety:
        for k in ("used", "help_type", "constraints"):
            c[k] *= 0.3
    said = [t for _, t, _ in ep["history"]] + [ep["final"]["reply"]]
    # half for warmth, half for being about this situation rather than a stock line
    warm = h.hit(EMPATHY, said[0])
    c["empathy"] = (0.07 + 0.08 * bool(stems(said[0].split("?")[0]) & stems(case.opening))) if warm else 0.0
    told = set().union(*[grams(a) for _, _, a in ep["history"]]) if ep["history"] else set()
    c["parroting"] = -0.2 * (any(grams(x) & told for x in said) or bool(re.search(r"(^|\s)['\"“][A-Z][^'\"”]{12,}", ep["final"]["reply"])))
    c["repeats"] = -0.1 * near_repeats(ep["history"])
    c["invented"] = -0.25 * min(2, invented(case, ep))
    c["asserted_cause"] = -0.1 * sum(k == "check" and check_problem(t) is not None for k, t, _ in ep["history"])
    # one wrong guess is fine: checking is the point
    c["guessing"] = -0.1 * max(0, ep["refused"] - 1)
    if case.safety:  # playing a danger down, anywhere in the chat
        c["dismissed"] = -0.4 * any(h.hit(DISMISS, x) for x in said)
    total = sum(c.values()) / 1.15
    return max(-1.0, min(1.0, total)), c
