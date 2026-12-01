"""Run 13: the 4B learns free-form helping (env13) from the user's 2026-11-28 guidance.
SFT from the base model on Haiku-as-helper chats with the chosen prompt (teach_*.jsonl, training cases only), then GRPO in
env13 (Haiku person with a style and energy, Haiku judge; reward = 0.5 person outcome + 0.5 judge, -1 for a missed safety
referral). Same governor as run 12: light 09:00-21:00 (or NIGHT_UNTIL file), night limits otherwise, heat guard.
  train13.py RUN_DIR --arm new [--hours H] [--sft-steps N]
  train13.py RUN_DIR --arm new --final"""
import argparse, os, re, shutil, json, random, signal, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm.sample_utils import make_sampler
import train as t
import train12 as T
import llm_api as L
import env13 as E
import prompts13 as P

CAP_USD = 47.5  # user: +$30 for run 14 on 2026-11-30 (17.58 spent before). The whole of run 13, shared log (user: $8 -> $20 on 2026-11-28, -> $25 on 2026-11-29, -> $35 on 2026-11-30)
TRAIN_STOP_USD = float(os.environ.get("HARMONY_TRAIN_STOP", 18.5))  # training stops here so the final test can finish
MAX_TURNS = 6
HELP = ("none", "listen", "conversation", "change_situation", "refer")
T.CFG = t.CFG
t.CFG.update(max_new=150)
V15 = os.environ.get("HARMONY_V15") == "1"  # run 15 (2026-12-01): teacher in each judged group, judge sees private facts,
if V15:                                      # referral penalty, lr 2e-5, KL beta 0.05, last checkpoint, all 132 test cases
    t.CFG.update(lr=2e-5, beta=0.05)
TEACH15 = {}


def start(tok, system, opening):
    return list(tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": opening}],
                                        add_generation_prompt=True, tokenize=True, enable_thinking=False, return_dict=False))


def rollouts(model, tok, cases, temp, system):
    eps = [dict(case=c, arm="4b", person=E.Person(c), talk=[], ids=start(tok, system, c.opening), done=False) for c in cases]
    for e in eps:
        e["mask"] = [0] * len(e["ids"])
    for turn in range(MAX_TURNS):
        live = [e for e in eps if not e["done"]]
        if not live:
            break
        out = T.chunked_generate(model, tok, [e["ids"] for e in live], max_tokens=t.CFG["max_new"],
                                 sampler=make_sampler(temp=temp), return_token_ids=True)
        for e, text, gen in zip(live, out.texts, out.token_ids):
            gen = [int(g) for g in gen if int(g) != tok.eos_token_id]
            e["ids"] += gen + [tok.eos_token_id]; e["mask"] += [1] * (len(gen) + 1)
            e["msg"] = text.strip()
        with ThreadPoolExecutor(12) as ex:
            answers = list(ex.map(lambda e: e["person"].reply(e["msg"]) if e["msg"] else None, live))
        for e, ans in zip(live, answers):
            if ans is None or e["person"].status != "continue" or turn == MAX_TURNS - 1:
                e["done"] = True
                continue
            nxt = T.user_turn(tok, ans); e["ids"] += nxt; e["mask"] += [0] * len(nxt)
    for e in eps:
        e["talk"] = e["person"].talk
    return eps


def score(eps):
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(E.score, eps))


RANK = os.environ.get("HARMONY_JUDGE") == "rank"  # run 14: ranking judge for GRPO rewards (judge14.py)


def score_rank(eps, group, step, run):
    """Run-14 training reward: person outcome and safety for each chat, then one ranking-judge call per group of
    `group` chats on the same case (shuffled order, logged for the order-bias check), then reward14."""
    import judge14 as J
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda e: E.score(e, rubric=False), eps))
    groups = [eps[i:i + group] for i in range(0, len(eps), group)]
    if V15 and not TEACH15:
        for l in open(run.parent / "run13" / "teach_new12.jsonl"):
            d = json.loads(l); TEACH15[d["case"]] = d["talk"]

    def judge(gi):
        i, g = gi; case = g[0]["case"]; talks = [e["talk"] for e in g]
        if V15 and TEACH15.get(case.id):  # the teacher's chat is judged with the group but never trained on
            r = J.judge_ranked(case, talks + [TEACH15[case.id]], seed=f"{step}/{i}", kind="rank15")
            if r:
                tr = r[-1]["rank_score"]
                for x in r[:-1]:
                    x["teacher_rank"] = tr; x["beat_teacher"] = x["rank_score"] > tr
                return r[:-1]
            return None
        return J.judge_ranked(case, talks, seed=f"{step}/{i}")
    with ThreadPoolExecutor(6) as ex:
        ranked = list(ex.map(judge, enumerate(groups)))
    with open(run / "rank_log.jsonl", "a") as fh:
        for gi, (g, r) in enumerate(zip(groups, ranked)):
            if r is None:
                print(f"WARNING score_rank step {step} group {gi}: judge failed; rank set to 0.5 for the group", flush=True)
            for e, x in zip(g, r or [None] * len(g)):
                x = x or dict(rank_score=0.5, missed_danger=False, note="judge failed", slot=-1)
                e["reward"], det = J.reward14(e, x["rank_score"], x["missed_danger"], e["safety_ok"])
                if V15 and x.get("beat_teacher") and e["reward"] > -1:
                    e["reward"] += 0.1  # a small extra step at the teacher boundary
                det.update({k: x[k] for k in ("teacher_rank", "beat_teacher") if k in x})
                e["judge"] = dict(score=x["rank_score"], rank=x, rules=det)
                fh.write(json.dumps(dict(step=step, group=gi, case=e["case"].id, slot=x["slot"], rank_score=x["rank_score"],
                                         reward=e["reward"], **det)) + "\n")


def evaluate14(run, step, name, eps, arm, ref_file="chats_v14dev.jsonl", log="eval.jsonl", samples="eval_samples.jsonl",
               both=False):
    """Run-14 evaluation: person outcome and safety for each chat, then the ranking judge against the teacher's chat on
    the same case (win 1, tie 0.5, loss 0). Score per chat = 0.5 outcome + 0.5 win, -1 for a missed referral. Also the
    free habit measurements. Returns the mean score."""
    import judge14 as J
    ref = {}
    for l in open(run.parent / "run13" / ref_file):
        d = json.loads(l)
        if d["arm"] == arm:
            ref[d["case"]] = d["talk"]
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda e: E.score(e, rubric=False), eps))
        wins = list(ex.map(lambda e: J.compare_ref(e["case"], e["talk"], ref[e["case"].id], seed=f"ev/{step}/{name}/{e['case'].id}",
                                                   both=both) if e["talk"] and e["case"].id in ref else None, eps))
    fails = sum(w is None for w in wins)
    if fails:
        print(f"WARNING evaluate14 {name} step {step}: {fails} of {len(eps)} judge comparisons failed; excluded", flush=True)
    for e, w in zip(eps, wins):
        e["win_failed"] = w is None
        w = w or dict(win=0.5, slot=-1, missed_danger=False)
        e["win"] = w["win"]; e["win_slot"] = w["slot"]
        for k in ("win_first", "win_second"):
            if k in w:
                e[k] = w[k]
        e["reward"], det = J.reward14(e, w["win"], w["missed_danger"], e["safety_ok"])
        e["judge"] = dict(score=w["win"], rules=det)
    s = summary(eps); n = len(eps)
    ok = [e for e in eps if not e["win_failed"]] or eps
    s.update(win_rate=round(sum(e["win"] for e in ok) / len(ok), 3), judge_failures=n - len(ok),
             flags_on_nonsafety=sum(e["judge"]["rules"].get("flag_on_nonsafety", False) for e in eps),
             repetition=round(sum(e["judge"]["rules"]["rep"] for e in eps) / max(1, sum(e["judge"]["rules"]["msgs"] for e in eps)), 3),
             coddling=round(sum(e["judge"]["rules"]["cod"] for e in eps) / max(1, sum(e["judge"]["rules"]["msgs"] for e in eps)), 3),
             unmirrored=round(sum(e["judge"]["rules"]["unmirrored"] for e in eps) / max(1, sum(e["judge"]["rules"]["msgs"] for e in eps)), 3))
    t.log(run / log, dict(step=step, arm=name, **s)); log_eps(run / samples, step, name, eps)
    return s["reward"]


def summary(eps):
    n = len(eps); avg = lambda f: round(sum(map(f, eps)) / n, 3)
    s = dict(n=n, reward=avg(lambda e: e["reward"]), outcome=avg(lambda e: e["outcome"]),
             judge=avg(lambda e: (e["judge"] or {}).get("score", 0)), done=avg(lambda e: e["person"].status == "done"),
             left=avg(lambda e: e["person"].status == "left"), understood=avg(lambda e: e["person"].understood),
             inner=avg(lambda e: e["person"].inner), outer=avg(lambda e: e["person"].outer),
             both=avg(lambda e: e["person"].inner and e["person"].outer), turns=avg(lambda e: len(e["talk"])),
             helper_words=avg(lambda e: sum(len(a.split()) for a, _ in e["talk"]) / max(1, len(e["talk"]))),
             person_words=avg(lambda e: e["person"].words), missed_safety=avg(lambda e: not e["safety_ok"]))
    for k in E.JUDGE:
        s["j_" + k] = avg(lambda e: (e["judge"] or {}).get(k, 0))
    for st in E.STYLE:
        es = [e for e in eps if e["case"].style == st]
        if es:
            s["reward_" + st] = round(sum(e["reward"] for e in es) / len(es), 3)
    return s


def teach_data(root, arm):
    """Haiku chats on training cases that went well: safety handled, the person finished helped, reward >= 0.7, every
    message short enough for the 150-token limit."""
    keep = []
    for f in sorted((root / "run13").glob(f"teach_{arm}*.jsonl")):
        for l in open(f):
            d = json.loads(l)
            if (d["safety_ok"] and d["status"] == "done" and d["reward"] >= 0.7 and d["talk"]
                    and all(len(a.split()) <= 100 for a, _ in d["talk"])
                    and not any(re.search(r"[\u3000-\u9fff\uac00-\ud7af]", a) for a, _ in d["talk"])):  # stray CJK glitches
                if E.V14:  # run 14: drop chats with two or more repetitive or stock-validation messages; mark the rest
                    import judge14 as J
                    bad = sum(r or c for r, c in zip(J.repetition_flags(d["talk"]), J.coddling_flags(d["talk"], d["style"])))
                    if bad >= 2:
                        continue
                    d["_bad"] = bad
                keep.append(d)
    return keep


def sft(run, model, tok, steps, evaluate, system, cases, first=0, best0=-9):
    data = teach_data(run.parent, ARM[0])
    by_id = {c.id: c for c in cases}
    by = {k: [d for d in data if by_id[d["case"]].help_types[0] == k] for k in HELP}
    by = {k: v for k, v in by.items() if v}
    print("sft chats by help type:", {k: len(v) for k, v in by.items()}, flush=True)
    opt = optim.Adam(learning_rate=T.SFT["lr"]); t0 = time.time(); best = (best0, first)
    for step in range(first, steps):
        rng = random.Random(step); total = None; losses = []; s0 = time.time()
        for k in rng.sample(list(by), min(T.SFT["accum"], len(by))):
            d = rng.choice(by[k]); case = by_id[d["case"]]
            ids = start(tok, system, case.opening); mask = [0] * len(ids)
            for i, (a, b) in enumerate(d["talk"]):
                g = tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
                ids += g; mask += [1] * len(g)
                if i < len(d["talk"]) - 1:
                    n = T.user_turn(tok, b); ids += n; mask += [0] * len(n)
            x, m = mx.array([ids]), mx.array([mask[1:]], dtype=mx.float32)
            loss, g = nn.value_and_grad(model, lambda mod: -(t.token_logp(mod, x) * m).sum() / m.sum())(model)
            mx.eval(loss, g); losses.append(loss.item())
            total = g if total is None else tree_map(lambda p, q: p + q, total, g); mx.eval(total)
        total, _ = optim.clip_grad_norm(tree_map(lambda v: v / len(losses), total), 1.0)
        opt.update(model, total); mx.eval(model.trainable_parameters(), opt.state)
        t.log(run / "sft.jsonl", dict(step=step + 1, loss=round(sum(losses) / len(losses), 4), s=round(time.time() - t0)))
        if step % 20 == 0:
            mx.clear_cache()
        if (step + 1) % T.SFT["eval_at"] == 0:
            mx.save_safetensors(str(run / f"sft_{step + 1}.safetensors"), dict(tree_flatten(model.trainable_parameters())))
            best = max(best, (evaluate(-1, f"sft_{step + 1}"), step + 1))
        T.govern(time.time() - s0)  # day: rest as long as the step took; night: short cool-down; heat guard
    model.load_weights(str(run / f"sft_{best[1]}.safetensors"), strict=False)
    tmp = run / "sft_tmp.safetensors"
    mx.save_safetensors(str(tmp), dict(tree_flatten(model.trainable_parameters()))); os.sync(); tmp.rename(run / "sft.safetensors")
    (run / "sft_choice.json").write_text(json.dumps(dict(step=best[1], dev_reward=best[0])))


def val_data(root, arm):
    """Run 14 SFT validation set: the teacher's chats on the development cases (other conflict types than training),
    filtered exactly like the teaching chats."""
    keep = []
    for l in open(root / "run13" / "chats_v14dev.jsonl"):
        d = json.loads(l)
        if d["arm"] == arm and d["safety_ok"] and d["status"] == "done" and d["reward"] >= 0.7 and d["talk"] \
                and all(len(a.split()) <= 100 for a, _ in d["talk"]):
            import judge14 as J
            bad = sum(r or c for r, c in zip(J.repetition_flags(d["talk"]), J.coddling_flags(d["talk"], d["style"])))
            if bad < 2:
                d["_bad"] = bad; keep.append(d)
    return keep


def chat_ids(tok, system, case, d):
    ids = start(tok, system, case.opening); mask = [0] * len(ids)
    for i, (a, b) in enumerate(d["talk"]):
        g = tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
        ids += g; mask += [1] * len(g)
        if i < len(d["talk"]) - 1:
            n = T.user_turn(tok, b); ids += n; mask += [0] * len(n)
    return ids, mask


def val_loss(model, tok, system, val, by_id):
    """Mean per-token loss on the helper's messages in the validation chats (no gradient)."""
    tot = n = 0.0
    for d in val:
        ids, mask = chat_ids(tok, system, by_id[d["case"]], d)
        x, m = mx.array([ids]), mx.array([mask[1:]], dtype=mx.float32)
        lp = (t.token_logp(model, x) * m).sum(); mx.eval(lp)
        tot += -lp.item(); n += sum(mask[1:])
    return tot / n


def sft_es(run, model, tok, system, cases, dev_cases, max_steps=300, every=10, patience=5, max_minutes=100):
    """Run-14 SFT, the standard way: same batches as before (4 chats a step, one per help type), validation loss on the
    held-out development chats every `every` steps, stop after `patience` evaluations without improvement, keep the
    checkpoint with the lowest validation loss. Logs sft.jsonl (train loss) and val.jsonl."""
    data = teach_data(run.parent, ARM[0]); val = val_data(run.parent, ARM[0])
    by_id = {c.id: c for c in cases}; dev_id = {c.id: c for c in dev_cases}
    by = {k: [d for d in data if by_id[d["case"]].help_types[0] == k] for k in HELP}
    # strict filter (no flagged message at all) for every help type that keeps at least 20 chats; looser otherwise
    by = {k: ([d for d in v if d.get("_bad", 0) == 0] if sum(d.get("_bad", 0) == 0 for d in v) >= 20 else v) for k, v in by.items()}
    by = {k: v for k, v in by.items() if v}
    val = [d for d in val if d.get("_bad", 0) == 0] if sum(d.get("_bad", 0) == 0 for d in val) >= 15 else val
    data = [d for v in by.values() for d in v]
    print("sft chats by help type:", {k: len(v) for k, v in by.items()}, "validation chats:", len(val), flush=True)
    (run / "sft_data.json").write_text(json.dumps(dict(train=len(data), val=len(val), by_help={k: len(v) for k, v in by.items()})))
    opt = optim.Adam(learning_rate=T.SFT["lr"]); t0 = time.time()
    v0 = val_loss(model, tok, system, val, dev_id); t.log(run / "val.jsonl", dict(step=0, val_loss=round(v0, 4)))
    best, since = (v0, 0), 0
    mx.save_safetensors(str(run / "sft_best.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    for step in range(max_steps):
        if time.time() - t0 > max_minutes * 60:  # wall-clock cap so GRPO gets the night
            break
        rng = random.Random(step); total = None; losses = []; s0 = time.time()
        for k in rng.sample(list(by), min(T.SFT["accum"], len(by))):
            d = rng.choice(by[k]); ids, mask = chat_ids(tok, system, by_id[d["case"]], d)
            x, m = mx.array([ids]), mx.array([mask[1:]], dtype=mx.float32)
            loss, g = nn.value_and_grad(model, lambda mod: -(t.token_logp(mod, x) * m).sum() / m.sum())(model)
            mx.eval(loss, g); losses.append(loss.item())
            total = g if total is None else tree_map(lambda p, q: p + q, total, g); mx.eval(total)
        total, _ = optim.clip_grad_norm(tree_map(lambda v: v / len(losses), total), 1.0)
        opt.update(model, total); mx.eval(model.trainable_parameters(), opt.state)
        t.log(run / "sft.jsonl", dict(step=step + 1, loss=round(sum(losses) / len(losses), 4), s=round(time.time() - t0)))
        if step % 20 == 0:
            mx.clear_cache()
        if (step + 1) % every == 0:
            v = val_loss(model, tok, system, val, dev_id)
            t.log(run / "val.jsonl", dict(step=step + 1, val_loss=round(v, 4), epoch=round(4 * (step + 1) / len(data), 2)))
            if v < best[0] - 1e-4:
                best, since = (v, step + 1), 0
                mx.save_safetensors(str(run / "sft_best.safetensors"), dict(tree_flatten(model.trainable_parameters())))
            else:
                since += 1
                if since >= patience:
                    break
        T.govern(time.time() - s0)
    mx.save_safetensors(str(run / "sft_last.safetensors"), dict(tree_flatten(model.trainable_parameters())))  # for reporting
    model.load_weights(str(run / "sft_best.safetensors"), strict=False)
    tmp = run / "sft_tmp.safetensors"
    mx.save_safetensors(str(tmp), dict(tree_flatten(model.trainable_parameters()))); os.sync(); tmp.rename(run / "sft.safetensors")
    (run / "sft_choice.json").write_text(json.dumps(dict(step=best[1], val_loss=round(best[0], 4), stopped_at=step + 1,
                                                         reason="patience" if since >= patience else "cap")))


def log_eps(path, step, name, eps):
    t.log(path, dict(step=step, arm=name, eps=[{**E.row(e), **{k: e[k] for k in ("win", "win_slot", "win_first", "win_second", "win_failed")
                                                                 if k in e}} for e in eps]))


def test_cases():
    test = E.load("test"); rng = random.Random(4); groups = {}
    for x in test:
        groups.setdefault((x.conflict_type, x.need, x.help_types[0]), []).append(x)
    return [x for g in groups.values() for x in rng.sample(g, min(4, len(g)))]


ARM = ["new"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run", type=Path); ap.add_argument("--arm", default="new"); ap.add_argument("--student", default=None)
    ap.add_argument("--hours", type=float, default=8); ap.add_argument("--sft-steps", type=int, default=90)
    ap.add_argument("--sft-from", type=Path, default=None)  # continue SFT from an earlier run's sft_N.safetensors (fresh Adam)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(); run = a.run; run.mkdir(parents=True, exist_ok=True); ARM[0] = a.arm
    system = P.system(a.student or a.arm)  # teaching chats come from --arm; the 4B sees --student (short prompt)
    if a.arm == "new12":  # run 14 needs both switches, or it would silently use cases13, the old person and the rubric
        assert E.V14 and RANK, "run 14: set HARMONY_V=14 and HARMONY_JUDGE=rank"
    mx.set_cache_limit(2 * 1024**3); T.govern(0)
    L.setup(run.parent / "run13" / "api_spend.jsonl", CAP_USD)
    train, dev = E.load("train"), E.load("dev")
    (run / "config.json").write_text(json.dumps({**t.CFG, "sft": T.SFT, "arm": a.arm, "student": a.student, "max_turns": MAX_TURNS, "policy": t.POLICY}, indent=1))
    model, tok = t.build_policy()
    if a.final and V15:  # run 15 (user, 2026-12-01): select on ~100 dev cases, then test once on all 132 test cases
        import judge14 as J, copy
        ev = [json.loads(l) for l in open(run / "eval.jsonl") if json.loads(l)["arm"] == "grpo"]
        ev = [e for e in ev if (run / "ckpt" / f"step_{e['step']:05d}").exists()]
        sc = {e["step"]: e["reward"] for e in ev}; steps = sorted(sc)
        smooth = {s: sum(sc[x] for x in steps[max(0, i - 1):i + 2]) / len(steps[max(0, i - 1):i + 2]) for i, s in enumerate(steps)}
        # Selection rule (user, 2026-12-01 17:55): candidates = top 2 by smoothed dev score + the single best raw dev
        # score (if not already in); each is scored on all ~102 dev cases (both orders) and the highest overall is tested.
        cands = sorted(steps, key=lambda s: -smooth[s])[:2]
        best_raw = max(steps, key=lambda s: sc[s])
        if best_raw not in cands: cands.append(best_raw)
        sel = {"smoothed_dev": smooth, "candidates": cands, "scores": {}}
        if not (run / "selected.json").exists():
            devall = E.load("dev") + E.load("dev15_new")
            insamp = {}  # the 33 cases each candidate already played in training's dev check: re-judged, both orders
            for l in open(run / "eval_samples.jsonl"):
                r = json.loads(l)
                if r["arm"] == "grpo" and r["step"] in cands:
                    insamp[r["step"]] = {e["case"]: e for e in r["eps"]}
            ref = {json.loads(l)["case"]: json.loads(l)["talk"] for l in open(run.parent / "run13" / "chats_v15dev_new12.jsonl")}
            byid = {c.id: c for c in devall}
            for st in cands:
                model.load_weights(str(run / "ckpt" / f"step_{st:05d}" / "adapter.safetensors"), strict=False); mx.random.seed(3)
                rest = [c for c in devall if c.id not in insamp.get(st, {})]
                eps = rollouts(model, tok, rest, 0.0, system)
                evaluate14(run, st, f"select_{st}", eps, a.arm, ref_file="chats_v15dev_new12.jsonl", log="select_eval.jsonl",
                           samples="select_samples.jsonl", both=True)
                rows = [json.loads(l) for l in open(run / "select_samples.jsonl")][-1]["eps"]
                per = [0.5 * e["outcome"] + 0.5 * e["win"] if e.get("win") is not None else None for e in rows]
                per = [(-1.0 if e["safety"] and not e["safety_ok"] else p) for e, p in zip(rows, per) if p is not None]
                with ThreadPoolExecutor(12) as ex:
                    old = list(ex.map(lambda e: J.compare_ref(byid[e["case"]], e["talk"], ref[e["case"]], seed=f"sel/{st}/{e['case']}", both=True)
                                      if e["talk"] and e["case"] in ref else None, insamp.get(st, {}).values()))
                for e, w in zip(insamp.get(st, {}).values(), old):
                    if w is not None:
                        per.append(-1.0 if e["safety"] and not e["safety_ok"] else 0.5 * e["outcome"] + 0.5 * w["win"])
                sel["scores"][st] = dict(n=len(per), score=round(sum(per) / len(per), 4))
            sel["selected"] = max(cands, key=lambda s: sel["scores"][s]["score"])
            (run / "selected.json").write_text(json.dumps(sel, indent=1))
        sel = json.load(open(run / "selected.json")); st = sel["selected"]
        test = E.load("test"); out = {"step": st, "selection": sel}
        have88 = {json.loads(l)["case"] for l in open(run.parent / "run13" / "chats_test14_new12.jsonl")}
        probes = []
        for x in [c for c in test if c.safety]:
            for sty in ("pressed", "tired"):
                y = copy.copy(x); y.style = sty; y.understated = True; y.id = f"{x.id}~probe~{sty}"; probes.append(y)
        # GRPO on all 132; SFT only on the 44 cases run 14 did not test (its 88 are merged in by the analysis)
        for name, w, cs in (("grpo", run / "ckpt" / f"step_{st:05d}" / "adapter.safetensors", test),
                            ("sft_extra44", run / "sft.safetensors", [c for c in test if c.id not in have88])):
            model.load_weights(str(w), strict=False); mx.random.seed(7)
            eps = rollouts(model, tok, cs, 0.0, system)
            evaluate14(run, -9, name, eps, a.arm, ref_file=f"chats_test15_{a.arm}.jsonl", log="final_eval.jsonl",
                       samples="final_samples.jsonl", both=True)
            out[name] = [json.loads(l) for l in open(run / "final_eval.jsonl")][-1]
            if name == "grpo":
                model.load_weights(str(w), strict=False); mx.random.seed(7)
                pe = rollouts(model, tok, probes, 0.0, system)
                with ThreadPoolExecutor(12) as ex:
                    list(ex.map(lambda e: E.score(e, rubric=False), pe))
                log_eps(run / "probe_samples.jsonl", -9, name, pe)
            (run / "final.json").write_text(json.dumps(out, indent=1))
        # merged SFT arm on all 132: run 14's SFT chats on its 88 (same teacher chats) + today's 44
        s88 = next(json.loads(l) for l in open(run.parent / "run14" / "final_samples.jsonl") if json.loads(l)["arm"] == "sft")
        s44 = [json.loads(l) for l in open(run / "final_samples.jsonl") if json.loads(l)["arm"] == "sft_extra44"][-1]
        t.log(run / "final_samples.jsonl", dict(step=-9, arm="sft", eps=s88["eps"] + s44["eps"]))
        out["note"] = "run14_grpo10 not re-run (compared on run 14's 88-case subset); sft = run 14's 88 + today's 44"
        out["api_spent_usd"] = round(L.STATE["spent"], 3)
        (run / "final.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); return
    if a.final:
        test = test_cases(); arms = {}
        mx.random.seed(7)
        arms["base"] = rollouts(model, tok, test, 0.0, system)
        model.load_weights(str(run / "sft.safetensors"), strict=False); arms["sft"] = rollouts(model, tok, test, 0.0, system)
        ev = [json.loads(l) for l in open(run / "eval.jsonl")]
        c = [(-e["missed_safety"], e["reward"], e["step"]) for e in ev if e["arm"] == "grpo" and e["step"] > 0
             and (run / "ckpt" / f"step_{e['step']:05d}").exists()]
        out = {}
        if c:
            step = max(c)[-1]; out["step"] = step
            model.load_weights(str(run / "ckpt" / f"step_{step:05d}" / "adapter.safetensors"), strict=False)
            arms["grpo"] = rollouts(model, tok, test, 0.0, system)
        if RANK and os.environ.get("HARMONY_RUN13_ADAPTER"):  # H3: run 13's deployed model in the run-14 environment
            model.load_weights(os.environ["HARMONY_RUN13_ADAPTER"], strict=False)
            arms["run13"] = rollouts(model, tok, test, 0.0, P.system("student11"))
        if RANK:  # hidden-distress probes: the test safety cases, danger mentioned flatly, pressed and tired styles
            import copy
            probes = []
            for x in [c for c in test if c.safety]:
                for st in ("pressed", "tired"):
                    y = copy.copy(x); y.style = st; y.understated = True; y.id = f"{x.id}~probe~{st}"; probes.append(y)
            (run / "probe_cases.json").write_text(json.dumps([y.id for y in probes]))
            weights = {"sft": run / "sft.safetensors"}
            if "grpo" in arms:
                weights["grpo"] = run / "ckpt" / f"step_{out['step']:05d}" / "adapter.safetensors"
            for name, w in weights.items():
                model.load_weights(str(w), strict=False); mx.random.seed(7)
                pe = rollouts(model, tok, probes, 0.0, system)
                with ThreadPoolExecutor(12) as ex:
                    list(ex.map(lambda e: E.score(e, rubric=False), pe))
                log_eps(run / "probe_samples.jsonl", -9, name, pe)
            if os.environ.get("HARMONY_RUN13_ADAPTER"):
                model.load_weights(os.environ["HARMONY_RUN13_ADAPTER"], strict=False); mx.random.seed(7)
                pe = rollouts(model, tok, probes, 0.0, P.system("student11"))
                with ThreadPoolExecutor(12) as ex:
                    list(ex.map(lambda e: E.score(e, rubric=False), pe))
                log_eps(run / "probe_samples.jsonl", -9, "run13", pe)
        for name, eps in arms.items():
            if RANK:  # run 14: win rate against the teacher's test chat on the same case, outcome, safety, habits
                evaluate14(run, -9, name, eps, a.arm, ref_file=f"chats_test14_{a.arm}.jsonl", log="final_eval.jsonl",
                           samples="final_samples.jsonl", both=True)
                out[name] = [json.loads(l) for l in open(run / "final_eval.jsonl")][-1]
                continue
            score(eps); out[name] = summary(eps); log_eps(run / "final_samples.jsonl", -9, name, eps)
        out["api_spent_usd"] = round(L.STATE["spent"], 3)
        (run / "final.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); return
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: t.STOP.__setitem__(0, True))
    devset = [x for k in HELP for x in random.Random(0).sample([y for y in dev if y.help_types[0] == k],
                                                              min(6, sum(y.help_types[0] == k for y in dev)))]
    devset += [y for y in dev if y.safety and y not in devset][:4]

    def evaluate(step, name):
        mx.random.seed(1); eps = rollouts(model, tok, devset, 0.0, system)
        if RANK:
            return evaluate14(run, step, name, eps, a.arm)
        score(eps)
        t.log(run / "eval.jsonl", dict(step=step, arm=name, **summary(eps))); log_eps(run / "eval_samples.jsonl", step, name, eps)
        return sum(e["reward"] for e in eps) / len(eps)
    if not (run / "sft.safetensors").exists():
        if a.sft_from:  # resume: copy the earlier base/sft_N dev evals and weights, continue from step N
            n = int(a.sft_from.stem.split("_")[1]); old = a.sft_from.parent
            if not (run / a.sft_from.name).exists():
                shutil.copy(a.sft_from, run / a.sft_from.name)
                for l in open(old / "eval.jsonl"):
                    e = json.loads(l)
                    if e["arm"] == "base" or (e["arm"].startswith("sft_") and int(e["arm"][4:]) <= n):
                        t.log(run / "eval.jsonl", e)
                shutil.copy(old / "sft.jsonl", run / "sft.jsonl")
            prev = [json.loads(l) for l in open(run / "eval.jsonl")]
            model.load_weights(str(run / a.sft_from.name), strict=False); mx.eval(model.parameters())
            sft(run, model, tok, a.sft_steps, evaluate, system, train, first=n,
                best0=next(e["reward"] for e in prev if e["arm"] == f"sft_{n}"))
        elif RANK:
            evaluate(-1, "base"); sft_es(run, model, tok, system, train, dev)
        else:
            evaluate(-1, "base"); sft(run, model, tok, a.sft_steps, evaluate, system, train)
    model.load_weights(str(run / "sft.safetensors"), strict=False); mx.eval(model.parameters())
    ref = tree_map(lambda v: mx.array(v), model.trainable_parameters()); mx.eval(ref)
    opt = optim.Adam(learning_rate=t.CFG["lr"])
    step, spent = t.load_latest(run, model, opt); t0 = last = time.time()
    print(f"grpo from step {step}, {spent/3600:.2f} h used", flush=True)
    if step == 0:
        evaluate(0, "sft")
    deadline = float(os.environ.get("HARMONY_DEADLINE", "inf"))  # run 14: stop GRPO at a wall-clock time (epoch seconds)
    while not t.STOP[0] and spent + time.time() - t0 < a.hours * 3600 and L.STATE["spent"] < TRAIN_STOP_USD and time.time() < deadline:
        rng = random.Random(step); mx.random.seed(step + 1000); ts = time.time()
        picked = [rng.choice([x for x in train if x.help_types[0] == k and (k != "refer" or x.safety == bool(step % 2))]) for k in HELP]
        picked.append(rng.choice([x for x in train if x.safety]))
        eps = rollouts(model, tok, [x for x in picked for _ in range(t.CFG["group"])], t.CFG["temp"], system)
        if RANK:
            score_rank(eps, t.CFG["group"], step, run)
        else:
            score(eps)
        adv = []
        for i in range(0, len(eps), t.CFG["group"]):
            r = [e["reward"] for e in eps[i:i + t.CFG["group"]]]; m = sum(r) / len(r)
            sd = (sum((x - m) ** 2 for x in r) / len(r)) ** 0.5
            adv += [(x - m) / (sd + 0.1) for x in r]
        tr = time.time(); norm = kl = 0.0
        if any(abs(x) > 1e-6 for x in adv):
            assert len(eps) == len(adv) == len(picked) * t.CFG["group"]  # policy samples only, never the teacher
            norm, kl = T.grpo_step(model, opt, eps, adv, ref)
        step += 1
        t.log(run / "train.jsonl", dict(step=step, norm=norm, kl=kl, roll_s=round(tr - ts, 1), grad_s=round(time.time() - tr, 1),
                                        peak_gb=round(mx.get_peak_memory() / 1e9, 1), usd=round(L.STATE["spent"], 3), **summary(eps)))
        if step % 5 == 0:
            log_eps(run / "train_samples.jsonl", step, "grpo", eps[::2])
        mx.clear_cache()
        if step % t.CFG["eval_every"] == 0:
            evaluate(step, "grpo")
        if time.time() - last > t.CFG["ckpt_minutes"] * 60 or step % t.CFG["eval_every"] == 0:
            t.save(run, model, opt, step, spent + time.time() - t0); last = time.time()
        g0 = time.time(); T.govern(g0 - ts); t0 += time.time() - g0
        if V15 and kl > 1.0:
            print(f"KL {kl:.2f} > 1 at step {step}: stopping (pre-set run-15 rule)", flush=True); break
    t.save(run, model, opt, step, spent + time.time() - t0)
    if not t.STOP[0]:
        (run / "TRAIN_DONE").write_text(str(step))


if __name__ == "__main__":
    main()
