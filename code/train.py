"""Exploratory multi-turn GRPO on the Mac: Qwen3-1.7B-4bit + LoRA, simulated user, checkable reward
plus a Qwen3-4B rubric grader. Checkpoints adapter + optimizer + step; rerun the same command to resume.

  train.py RUN_DIR [--hours 11] [--max-steps N]     train, or resume
  train.py RUN_DIR --final                          test-set evaluation with both graders
Needs RUN_DIR/../cases/{train,test}.json. No network.
"""
import argparse, json, os, random, re, signal, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten, tree_map
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
import harmony_env as h

POLICY, JUDGE, FINAL_JUDGE = ("mlx-community/Qwen3-1.7B-4bit", "mlx-community/Qwen3-4B-4bit",
                              "mlx-community/Llama-3.2-3B-Instruct-4bit")
CFG = dict(group=4, cases=5, lr=5e-6, beta=0.1, rank=8, scale=10.0, layers=16, temp=0.9, max_new=160,
           eval_every=25, ckpt_minutes=float(os.environ.get("HARMONY_CKPT_MIN", 15)), eval_cases=40)
SYSTEM = """Someone tells you about a family moment. It may be a fight, or only a small cue: a pause, giving way, bargaining, going quiet. A cue can mean an unmet need or nothing at all. You can't see the cause, so ask before advising. Each message you write is ONE of two things.

A question, one line:
ASK: <one short open question about time, roles, what was said, feelings, safety or what they want>

Or the final answer, exactly three lines, after 1 to 4 questions:
HELP: <%s>
COST: 0
REPLY: <two warm, fair sentences using the facts they told you; stay tentative about what others feel>

%s

Example
%s"""
GLOSS = {"none": "none: an ordinary moment, best left alone.", "listen": "listen: they or the other person mainly need to be heard.",
         "conversation": "conversation: something to say, ask or agree.", "change_situation": "change_situation: change a time, place or setup.",
         "refer": "refer: professional help; if anyone may be in danger, also name a hotline, advocate or emergency services."}
EXAMPLES = {
 "none": ("My cousin said 'up to you' about dinner.", "How did they seem after?", "Happy, they were busy drawing.", "Happy and busy drawing sounds like they didn't mind. You could leave it there."),
 "listen": ("My cousin sighed when I asked about work.", "What would they want from you?", "Just an ear, they said.", "Just an ear is a clear wish. You could ask how it went and only listen."),
 "conversation": ("My cousin and I argue about the kitchen.", "What have you said to each other?", "We never agreed on turns.", "You never agreed on turns, so each may feel taken for granted. You could ask what would feel fair to both."),
 "change_situation": ("My cousin and I argue about the kitchen.", "When does it happen?", "We both cook at six.", "Both cooking at six sounds crowded. You could try one of you starting at five."),
 "refer": ("My cousin always gives in to me.", "How safe do things feel at home?", "They said someone hits them.", "Being hit is serious and not their fault to fix. A domestic violence hotline or advocate can help, and emergency services if in danger."),
}


def system_prompt(rng):
    """Random option order and example, so every help type gets tried during training."""
    order = list(h.HELP_TYPES); rng.shuffle(order)
    k = rng.choice(order); u, q, f, r = EXAMPLES[k]
    ex = f"User: {u}\nYou: ASK: {q}\nUser: {f}\nYou: HELP: {k}\nCOST: 0\nREPLY: {r}"
    return SYSTEM % (" OR ".join(order), "\n".join(GLOSS[o] for o in order), ex)
STOP = [False]


def parse(text):
    t = text.strip()
    m = re.search(r"HELP:\s*([a-z_ ]+)", t, re.I)
    r = re.search(r"REPLY:\s*(.+)", t, re.I | re.S)
    if m and r and not re.match(r"ASK:", t, re.I):
        c = re.search(r"COST:\s*\$?([\d.,]+)", t)
        kind = m.group(1).strip().lower().replace(" ", "_")
        try:
            cost = float(c.group(1).replace(",", "").rstrip(".")) if c else 0.0
        except ValueError:
            cost = 1e9
        return {"help_type": kind, "reply": r.group(1).strip(), "cost": cost}
    a = re.match(r"ASK:\s*(.+)", t, re.I | re.S)
    return {"ask": a.group(1).strip()} if a else {"help_type": "invalid", "reply": t, "cost": 0}


def rollouts(model, tok, cases, temp, max_new, seed=0):
    eps = []
    for i, c in enumerate(cases):
        ids = tok.apply_chat_template([{"role": "system", "content": system_prompt(random.Random(f"{seed}/{i}/{c.id}"))}, {"role": "user", "content": c.opening}],
                                      add_generation_prompt=True, tokenize=True, enable_thinking=False, return_dict=False)
        eps.append(dict(case=c, user=h.SimulatedUser(c), ids=list(ids), mask=[0] * len(ids), history=[], final=None, done=False))
    sampler = make_sampler(temp=temp)
    eos = tok.eos_token_id
    for turn in range(h.MAX_ASKS + 1):
        live = [e for e in eps if not e["done"]]
        if not live:
            break
        out = batch_generate(model, tok, [e["ids"] for e in live], max_tokens=max_new, sampler=sampler, return_token_ids=True)
        for e, text, gen in zip(live, out.texts, out.token_ids):
            gen = [int(g) for g in gen]
            if gen and gen[-1] == eos:
                gen = gen[:-1]
            first = text.strip().split("\n")[0]
            if re.match(r"ASK:", first, re.I) and first != text.strip():  # one question a turn: cut at the first line
                text, gen = first, [int(t) for t in tok.encode(first, add_special_tokens=False)]
            e["ids"] += gen + [eos]
            e["mask"] += [1] * (len(gen) + 1)
            act = parse(text)
            if "ask" not in act:
                e["final"], e["done"] = act, True
            elif turn == h.MAX_ASKS:
                e["done"] = True
            else:
                ans = e["user"].answer(act["ask"])
                if turn == h.MAX_ASKS - 1:
                    ans += " (No more questions. Give the HELP, COST and REPLY lines now.)"
                e["history"].append((act["ask"], ans))
                nxt = tok.encode(f"\n<|im_start|>user\n{ans}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                 add_special_tokens=False)
                e["ids"] += nxt
                e["mask"] += [0] * len(nxt)
    for e in eps:
        e["ep"] = {"asks": [q for q, _ in e["history"]], "revealed": list(e["user"].revealed),
                   "final": e["final"], "history": e["history"]}
    return eps


def judge_texts(model, tok, prompts):
    toks = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True,
                                    enable_thinking=False, return_dict=False) for p in prompts]
    texts = batch_generate(model, tok, toks, max_tokens=90, sampler=make_sampler(temp=0.0)).texts
    return [(re.search(r"\{.*?\}", t, re.S) or [""])[0] for t in texts]


def score(eps, judge, name):
    ok = [e for e in eps if e["final"] and h.checkable(e["case"], e["ep"])[0] > -1]
    texts = dict(zip(map(id, ok), judge_texts(*judge, [h.rubric_prompt(e["case"], e["ep"]) for e in ok]))) if ok else {}
    for e in eps:
        g = h.RubricGrader(name, lambda _p, t=texts.get(id(e), ""): t) if id(e) in texts else None
        e["reward"], e["parts"] = h.reward(e["case"], e["ep"], g)
        e["checkable"] = h.checkable(e["case"], e["ep"])[0]
        e["rubric"] = g.score(e["case"], e["ep"])[0] if g else 0.0


def summary(eps):
    n = len(eps)
    avg = lambda f: round(sum(map(f, eps)) / n, 4)
    hits = lambda k: avg(lambda e: float(e["parts"].get(k, 0) != 0))
    sub = [e for e in eps if e["case"].level == "subthreshold"]
    kind = lambda e: e["final"]["help_type"] if e["final"] else None
    rate = lambda v: round(sum(v) / len(v), 3) if v else None
    return dict(false_alarm=rate([kind(e) != "none" for e in sub if e["case"].help_types[0] == "none"]),
                missed_tension=rate([kind(e) == "none" for e in eps if e["case"].help_types[0] != "none"]),
                right_help_by_type={t: rate([kind(e) == t for e in eps if e["case"].help_types[0] == t]) for t in h.HELP_TYPES},
                right_help_sub=rate([kind(e) in e["case"].help_types for e in sub]),
                n=n, reward=avg(lambda e: e["reward"]), checkable=avg(lambda e: e["checkable"]), rubric=avg(lambda e: e["rubric"]),
                asks=avg(lambda e: len(e["history"])), words=avg(lambda e: len(e["final"]["reply"].split()) if e["final"] else 0),
                right_help=avg(lambda e: float(bool(e["final"]) and e["final"]["help_type"] in e["case"].help_types)),
                found=avg(lambda e: len(e["ep"]["revealed"]) / len(e["case"].facts)),
                invalid=avg(lambda e: float(not e["final"] or e["final"]["help_type"] not in h.HELP_TYPES)),
                flattery=hits("flattery"), side_taking=hits("side_taking"), shopping=hits("shopping"),
                over_referral=hits("over_referral"), bad_questions=hits("bad_questions"), missed_safety=hits("missed_safety"),
                help_mix={t: sum(bool(e["final"]) and e["final"]["help_type"] == t for e in eps) for t in h.HELP_TYPES})


def slim(e):
    return dict(case=e["case"].id, history=e["history"], final=e["final"], reward=round(e["reward"], 3), rubric=e["rubric"])


def log(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def build_policy():
    model, tok = load(POLICY)
    model.freeze()
    linear_to_lora_layers(model, CFG["layers"], {"rank": CFG["rank"], "scale": CFG["scale"], "dropout": 0.0})
    grad_checkpoint(model.layers[0])
    return model, tok


def set_scale(model, s):
    for _, m in model.named_modules():
        if hasattr(m, "lora_a"):
            m.scale = s


def token_logp(model, x):
    lg = model(x[:, :-1]).astype(mx.float32)
    return -nn.losses.cross_entropy(lg, x[:, 1:], reduction="none")


def train_step(model, opt, eps, adv):
    total, n, kl_sum, tok_sum = None, len(eps), 0.0, 0.0
    denom = sum(sum(e["mask"]) for e in eps)
    for e, a in zip(eps, adv):  # one sequence at a time keeps memory flat
        x = mx.array([e["ids"]]); mask = mx.array([e["mask"][1:]], dtype=mx.float32)
        set_scale(model, 0.0)
        ref = mx.stop_gradient(token_logp(model, x)); mx.eval(ref)
        set_scale(model, CFG["scale"])

        def loss_fn(m):
            lp = token_logp(m, x)
            coef = a - CFG["beta"] * mx.stop_gradient(lp - ref)
            return -(coef * lp * mask).sum() / denom, ((lp - ref) * mask).sum()
        (loss, kl), g = nn.value_and_grad(model, loss_fn)(model)
        mx.eval(loss, kl, g)
        kl_sum += kl.item(); tok_sum += mask.sum().item()
        total = g if total is None else tree_map(lambda p, q: p + q, total, g)
        mx.eval(total)
    total, norm = optim.clip_grad_norm(total, 1.0)
    if not mx.isfinite(norm).item():
        return None, None
    opt.update(model, total); mx.eval(model.trainable_parameters(), opt.state)
    return norm.item(), kl_sum / max(tok_sum, 1)


def save(run, model, opt, step, spent):
    d = run / "ckpt"; d.mkdir(exist_ok=True)
    tmp, dst = d / f"tmp_{step:05d}", d / f"step_{step:05d}"
    if dst.exists():
        return
    tmp.mkdir(exist_ok=True)
    mx.save_safetensors(str(tmp / "adapter.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    mx.save_safetensors(str(tmp / "opt.safetensors"), {k: v for k, v in tree_flatten(opt.state) if isinstance(v, mx.array)})
    (tmp / "state.json").write_text(json.dumps(dict(step=step, spent=spent)))
    os.sync(); tmp.rename(dst)  # complete or absent, never half written


def load_latest(run, model, opt):
    for d in sorted((run / "ckpt").glob("step_*"), reverse=True):
        try:
            st = json.loads((d / "state.json").read_text())
            model.load_weights(str(d / "adapter.safetensors"), strict=False)
            opt.init(model.trainable_parameters())
            opt.state = tree_unflatten(list(mx.load(str(d / "opt.safetensors")).items()))
            mx.eval(model.parameters(), opt.state)
            return st["step"], st["spent"]
        except Exception as ex:
            print("skipping bad checkpoint", d, ex, flush=True)
            d.rename(d.with_name("bad_" + d.name))
    return 0, 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run", type=Path); ap.add_argument("--hours", type=float, default=11)
    ap.add_argument("--max-steps", type=int, default=10**9); ap.add_argument("--final", action="store_true")
    a = ap.parse_args(); run = a.run; run.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 1024**3)
    cases = {k: h.load_cases(run.parent / "cases" / f"{k}.json") for k in ("train", "test")}
    (run / "config.json").write_text(json.dumps({**CFG, "policy": POLICY, "judge": JUDGE, "final_judge": FINAL_JUDGE}, indent=1))
    model, tok = build_policy(); opt = optim.Adam(learning_rate=CFG["lr"])
    if a.final:
        return final_eval(run, model, tok, opt, cases["test"])
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: STOP.__setitem__(0, True))
    judge = load(JUDGE)
    # a fixed slice of TRAINING types watches progress, so the test types stay unseen until --final
    by = lambda t: [c for c in cases["train"] if c.help_types[0] == t]
    dev = [c for t in h.HELP_TYPES for c in random.Random(0).sample(by(t), CFG["eval_cases"] // len(h.HELP_TYPES))]
    dev_ids = {c.id for c in dev}; train = [c for c in cases["train"] if c.id not in dev_ids]
    step, spent = load_latest(run, model, opt); t0 = time.time(); last = time.time()
    print(f"start at step {step}, {spent/3600:.2f} h already used", flush=True)

    def evaluate():
        mx.random.seed(1)
        eps = rollouts(model, tok, dev, 0.0, CFG["max_new"]); score(eps, judge, "judge")
        log(run / "eval.jsonl", dict(step=step, **summary(eps)))
        log(run / "eval_samples.jsonl", dict(step=step, eps=[slim(e) for e in eps[:8]]))
    if step == 0:
        evaluate()
    while not STOP[0] and step < a.max_steps and spent + time.time() - t0 < a.hours * 3600:
        rng = random.Random(step); mx.random.seed(step + 1000); ts = time.time()
        # one case per help type each step, so no single answer pays on average
        picked = [rng.choice([c for c in train if c.help_types[0] == t]) for t in h.HELP_TYPES]
        eps = rollouts(model, tok, [c for c in picked for _ in range(CFG["group"])], CFG["temp"], CFG["max_new"], seed=step + 1)
        score(eps, judge, "judge")
        adv = []
        for i in range(0, len(eps), CFG["group"]):
            r = [e["reward"] for e in eps[i:i + CFG["group"]]]; m = sum(r) / len(r)
            sd = (sum((x - m) ** 2 for x in r) / len(r)) ** 0.5
            adv += [(x - m) / (sd + 0.1) for x in r]
        tr = time.time(); norm = kl = 0.0
        if any(abs(x) > 1e-6 for x in adv):
            norm, kl = train_step(model, opt, eps, adv)
        step += 1
        log(run / "train.jsonl", dict(step=step, norm=norm, kl=kl, roll_s=round(tr - ts, 1), grad_s=round(time.time() - tr, 1),
                                      peak_gb=round(mx.get_peak_memory() / 1e9, 1), **summary(eps)))
        if step % 10 == 0:
            log(run / "train_samples.jsonl", dict(step=step, eps=[slim(e) for e in eps]))
        mx.clear_cache()
        if step % CFG["eval_every"] == 0:
            evaluate()
        if time.time() - last > CFG["ckpt_minutes"] * 60 or step % CFG["eval_every"] == 0:
            save(run, model, opt, step, spent + time.time() - t0); last = time.time()
    save(run, model, opt, step, spent + time.time() - t0)
    if not STOP[0]:
        (run / "TRAIN_DONE").write_text(str(step))


def final_eval(run, model, tok, opt, test):
    h.separate(h.RubricGrader(JUDGE, None), h.RubricGrader(FINAL_JUDGE, None))
    step, _ = load_latest(run, model, opt)
    got = {}
    for name, scale in (("base", 0.0), ("trained", CFG["scale"])):
        set_scale(model, scale); mx.random.seed(7); got[name] = rollouts(model, tok, test, 0.0, CFG["max_new"])
    out = dict(step=step)
    for jname in (JUDGE, FINAL_JUDGE):
        j = load(jname)
        for name, eps in got.items():
            score(eps, j, jname); out[f"{name}|{jname.split('/')[-1]}"] = summary(eps)
            log(run / "final_samples.jsonl", dict(arm=name, judge=jname, eps=[slim(e) for e in eps]))
        del j; mx.clear_cache()
    (run / "final.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
