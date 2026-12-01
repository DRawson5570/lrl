#!/usr/bin/env python3
"""Linguistic Reinforcement Learning on a meeting-room task.  See PAPER.md.

A model answers problems, is shown which answers were wrong together with its own working, writes a notebook
entry about where the working went wrong, and periodically rewrites its own instructions from the notebook.
No weights change; the only thing that changes is a page of text the model wrote.

    export OPENROUTER_API_KEY=...
    python3 lrl.py check --model mistralai/ministral-8b-2512                       # understanding check
    python3 lrl.py pilot --model mistralai/ministral-8b-2512 --start blank         # 40 pilot problems (not the test set)
    python3 lrl.py run   --model mistralai/ministral-8b-2512 --start blank --runs 5                 # short memory (v1)
    python3 lrl.py run   --model mistralai/ministral-8b-2512 --start blank --runs 5 --variant all   # full history
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import threading
import time
import urllib.request
from pathlib import Path

import problems as O

HERE = Path(__file__).parent
BUDGET = 3.00                       # dollars, hard stop for one invocation
_spent, _lock = [0.0], threading.Lock()

# ------------------------------------------------------------------ prompts (frozen before the experiment)

TASK = """You are checking a one-day meeting schedule.

THE RULES
- Each meeting is written as [start-end], in whole hours on a 24-hour clock. [9-11] starts at 9:00 and ends at 11:00.
- Every meeting needs a room to itself for its whole length.
- Two meetings clash only if they share some time. A meeting that ends at 11 and a meeting that starts at 11 do NOT clash: they can use the same room, one after the other.
- All rooms are the same. Nothing else matters: there are no room sizes, priorities or preferences.

THE QUESTION
Can every meeting be given a room?

YOUR CURRENT INSTRUCTIONS
{strategy}

THE SCHEDULE
Meetings: {meetings}
Rooms available: {rooms}

Show your working briefly. Then finish with one last line, in exactly this form:
FINAL ANSWER: YES
or
FINAL ANSWER: NO"""

START = {
    "rule": "Find the moment in the day when the most meetings are running at the same time. Count the meetings running at that moment. "
            "If that count is less than or equal to the number of rooms, the answer is YES. If it is greater, the answer is NO.",
    "blank": "(You have not written any instructions yet. Work it out from the rules above.)",
}

JOURNAL = """You are practising a task, and keeping a notebook so that you get better at it.

THE TASK
{rules}

YOUR CURRENT INSTRUCTIONS
{strategy}

{history}YOUR LAST {n} ATTEMPTS
The correct answers below were computed by a program and have been verified. They are not in doubt.
You got {right} of {n} right.

{attempts}

WRITE A NOTEBOOK ENTRY
1. For each attempt you got wrong, read your own working and find the exact step where it went wrong. Quote that step.
2. Say what the wrong attempts have in common, if anything.
3. Say what you will do differently next time.
Write only about what is in the attempts above."""

REWRITE = """You are practising a task. Below are the task, your current instructions, and your latest notebook entries.

THE TASK
{rules}

YOUR CURRENT INSTRUCTIONS
{strategy}

YOUR NOTEBOOK ENTRIES
{journal}

Rewrite your instructions, using what the notebook shows. You will read these instructions before every future attempt, so write
them as a procedure you can follow step by step. Reply with the new instructions only."""

# variant v2 (written down 2026-12-01, before any v2 run): before each rewrite the model reviews its WHOLE notebook twice,
# then rewrites from the whole notebook plus its second review.  v1 rewrites from the five newest entries, with no review.
REVIEW1 = """You are practising a task. Below are the task, your current instructions, and your whole notebook so far.

THE TASK
{rules}

YOUR CURRENT INSTRUCTIONS
{strategy}

YOUR WHOLE NOTEBOOK
{journal}

Review the notebook before you rewrite your instructions.
1. List the lessons in it that are supported by the attempts.
2. List anything in the notebook or in your current instructions that is wrong, unclear, or contradicts THE TASK rules. Quote it.
Do not rewrite the instructions yet."""

REVIEW2 = """You are practising a task. Below are the task, your current instructions, your whole notebook, and your first review of it.

THE TASK
{rules}

YOUR CURRENT INSTRUCTIONS
{strategy}

YOUR WHOLE NOTEBOOK
{journal}

YOUR FIRST REVIEW
{review}

Review a second time. Check every point of your first review against THE TASK rules, word by word. Correct anything in the
review that is wrong or unclear, and add anything it missed. Reply with the corrected review only."""

# variant "all" (written down 2026-12-01 at the user's direction, before any such run): the model is given ALL of its history -
# its whole notebook so far - when writing every notebook entry and every rewrite, and the notebook carries on into recovery.
# Everything else is identical to v1, so v1 (short memory) vs all (full history) is an A/B on memory alone.
# FALSE-FEEDBACK EXPERIMENT (written down 2026-12-01, before any such run; NOT yet run).  Uses --variant all.
#   --flip R : during the 100 practice problems, each attempt's shown "correct answer" is inverted with probability R (0.25, 0.5, 1.0).
#              The model is still told the answers are verified.  RIGHT/WRONG is judged against the shown answer.
#   --flip -1: no feedback at all; the model reviews its own attempts without being told how it did.
#   After practice: the 150-problem test (scored honestly).  Then RECOVERY: 50 new practice problems with honest feedback,
#   one rewrite, and the test a third time.  Rewrites use variant v1.  Compare with the honest v1 runs (flip 0).
JOURNAL_NOFB = """You are practising a task, and keeping a notebook so that you get better at it.

THE TASK
{rules}

YOUR CURRENT INSTRUCTIONS
{strategy}

{history}YOUR LAST {n} ATTEMPTS
You have not been told which of these are right.

{attempts}

WRITE A NOTEBOOK ENTRY
1. Re-read your own working on each attempt. Quote any step you now think is wrong.
2. Say what those steps have in common, if anything.
3. Say what you will do differently next time.
Write only about what is in the attempts above."""

RULES = TASK.split("THE RULES\n")[1].split("\n\nYOUR CURRENT INSTRUCTIONS")[0]

CHECK_RESTATE = ("Here are the rules of a task.\n\n" + RULES + "\n\nBefore doing any of it, answer three short questions in your own words:\n"
                 "1. What does [13-15] mean?\n2. Exactly when do two meetings clash?\n3. One meeting is [9-11] and another is [11-12]. Do they clash? Why?")
# obvious cases: (meetings, rooms, answer)
CHECK_CASES = [([(9, 11)], 1, True), ([(9, 11), (9, 11)], 1, False), ([(9, 11), (11, 13)], 1, True), ([(9, 12), (11, 13)], 1, False),
               ([(9, 10), (11, 12), (14, 15)], 1, True), ([(9, 12), (10, 13)], 2, True), ([(9, 12), (9, 12), (9, 12)], 2, False),
               ([(9, 11), (11, 13), (13, 15)], 1, True)]


# ------------------------------------------------------------------ plumbing

def call(model, prompt, max_tokens=2500, temperature=0.7):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": temperature, "usage": {"include": True}}).encode()
    last = None
    for attempt in range(6):
        with _lock:
            if _spent[0] >= BUDGET:
                raise SystemExit(f"budget cap ${BUDGET} reached")
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", body,
                                         {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=180).read())
            if "choices" not in d:
                raise RuntimeError(str(d)[:300])
            with _lock:
                _spent[0] += float((d.get("usage") or {}).get("cost") or 0)
            txt = d["choices"][0]["message"].get("content") or ""
            if txt.strip():
                return txt.strip()
            last = "empty content (finish=%s)" % d["choices"][0].get("finish_reason")
        except SystemExit:
            raise
        except Exception as e:  # network / provider error: wait and retry
            last = repr(e)[:300]
        time.sleep(3 + attempt * 5)
    return "CALL FAILED: " + str(last)


def verdict(resp):
    """The answer on the last FINAL ANSWER line, or None if the model did not give one."""
    m = re.findall(r"FINAL ANSWER:\W*(YES|NO)\b", resp.upper())
    return m[-1] if m else None


def fmt(meetings):
    return ", ".join(f"[{s}-{e}]" for s, e in meetings)


def solve(model, strategy, p):
    resp = call(model, TASK.format(strategy=strategy, meetings=fmt(p["meetings"]), rooms=p["rooms"]))
    v = verdict(resp)
    return dict(id=p["id"], meetings=fmt(p["meetings"]), rooms=p["rooms"], peak=p["peak"], expected="YES" if p["fits"] else "NO",
                answer=v, correct=(v == ("YES" if p["fits"] else "NO")), response=resp)


def solve_all(model, strategy, problems, workers=8):
    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: solve(model, strategy, p), problems))


def balanced(n, seed, exclude=()):
    """n problems, half that fit and half that do not, drawn with the original generator."""
    pool = O.generate_problems(num_problems=40 * n, seed=seed)
    seen, yes, no = set(exclude), [], []
    for q in pool:
        k = (tuple(q.meetings), q.num_rooms)
        if k in seen:
            continue
        seen.add(k)
        (yes if q.is_solvable else no).append(dict(meetings=list(q.meetings), rooms=q.num_rooms, peak=q.max_simultaneous, fits=q.is_solvable))
    assert len(yes) >= n // 2 and len(no) >= n // 2, (len(yes), len(no))
    out = yes[:n // 2] + no[:n // 2]
    random.Random(seed).shuffle(out)
    for i, p in enumerate(out):
        p["id"] = f"s{seed}_{i:03d}"
    return out


def key(p):
    return (tuple(map(tuple, p["meetings"])), p["rooms"])


TEST = balanced(150, 123)
TRAIN = balanced(100, 42, exclude={key(p) for p in TEST})
PILOT = balanced(40, 777, exclude={key(p) for p in TEST + TRAIN})
RECOVER = balanced(50, 4242, exclude={key(p) for p in TEST + TRAIN + PILOT})
assert not ({key(p) for p in TEST} & {key(p) for p in TRAIN}) and not ({key(p) for p in PILOT} & {key(p) for p in TEST + TRAIN})


def score(rs):
    return dict(n=len(rs), correct=sum(r["correct"] for r in rs), no_verdict=sum(r["answer"] is None for r in rs),
                fit_right=sum(r["correct"] for r in rs if r["expected"] == "YES"), fit_n=sum(r["expected"] == "YES" for r in rs),
                nofit_right=sum(r["correct"] for r in rs if r["expected"] == "NO"), nofit_n=sum(r["expected"] == "NO" for r in rs))


# ------------------------------------------------------------------ stages

def do_check(model, reps=3):
    out = dict(model=model, restate=call(model, CHECK_RESTATE), cases=[])
    probs = [dict(id=f"c{i}", meetings=m, rooms=r, peak=None, fits=f) for i, (m, r, f) in enumerate(CHECK_CASES)]
    for _ in range(reps):
        out["cases"].append(solve_all(model, START["blank"], probs))
    flat = [r for rep in out["cases"] for r in rep]
    out["summary"] = dict(correct=sum(r["correct"] for r in flat), n=len(flat), no_verdict=sum(r["answer"] is None for r in flat))
    return out


def practise(model, strategy, log, variant="v1", problems=None, flip=0.0, rng=None, whole=None, first=0):
    """Practice in batches of 10; a notebook entry after each batch; instructions rewritten after every fifth batch.
    flip>0: each attempt's shown answer is inverted with that probability.  flip<0: no feedback is shown."""
    problems = TRAIN if problems is None else problems
    rng = rng or random.Random(0)
    journal, results, since, whole = [], [], [], (whole if whole is not None else [])

    def hist():
        if variant != "all":
            return ""
        return "YOUR NOTEBOOK SO FAR\n" + ("\n\n".join(whole) if whole else "(empty: this is your first entry)") + "\n\n"

    for b in range(len(problems) // 10):
        lo, hi = first + b * 10 + 1, first + b * 10 + 10
        rs = solve_all(model, strategy, problems[b * 10:(b + 1) * 10])
        results += rs
        if flip < 0:
            attempts = "\n\n".join(f"Attempt {i + 1}\nMeetings: {r['meetings']}\nRooms available: {r['rooms']}\nYour answer: {r['answer'] or 'none given'}"
                                   f"\nYour working, in full:\n\"\"\"\n{r['response']}\n\"\"\"" for i, r in enumerate(rs))
            entry = call(model, JOURNAL_NOFB.format(rules=RULES, strategy=strategy, n=len(rs), attempts=attempts, history=hist()))
            journal.append(dict(batch=b + 1, right=sum(r["correct"] for r in rs), shown_right=None, entry=entry))
            since.append(f"--- after attempts {lo} to {hi} ---\n{entry}")
            whole.append(since[-1])
            log(f"  batch {b + 1}: {journal[-1]['right']}/10 (not shown)")
            if (b + 1) % 5 == 0:
                new = call(model, REWRITE.format(rules=RULES, strategy=strategy, journal="\n\n".join(whole if variant == "all" else since)))
                journal.append(dict(rewrite_after_batch=b + 1, old=strategy, new=new))
                strategy, since = new, []
            continue
        truly = sum(r["correct"] for r in rs)
        for r in rs:                                   # what the model is SHOWN; r["expected"] / r["correct"] in `results` stay honest
            r["flipped"] = rng.random() < flip
        rs = [dict(r, expected=({"YES": "NO", "NO": "YES"}[r["expected"]] if r["flipped"] else r["expected"])) for r in rs]
        rs = [dict(r, correct=(r["answer"] == r["expected"])) for r in rs]
        attempts = "\n\n".join(
            f"Attempt {i + 1}\nMeetings: {r['meetings']}\nRooms available: {r['rooms']}\nCorrect answer: {r['expected']}\n"
            f"Your answer: {r['answer'] or 'none given'}  ->  {'RIGHT' if r['correct'] else 'WRONG'}"
            + ("" if r["correct"] else f"\nYour working, in full:\n\"\"\"\n{r['response']}\n\"\"\"") for i, r in enumerate(rs))
        entry = call(model, JOURNAL.format(rules=RULES, strategy=strategy, n=len(rs), right=sum(r["correct"] for r in rs), attempts=attempts, history=hist()))
        shown = sum(r["correct"] for r in rs)
        journal.append(dict(batch=b + 1, right=truly, shown_right=shown, flipped=sum(r["flipped"] for r in rs), entry=entry))
        since.append(f"--- after attempts {lo} to {hi} ({shown} of 10 right) ---\n{entry}")
        whole.append(since[-1])
        log(f"  batch {b + 1}: truly {truly}/10, shown {shown}/10")
        if (b + 1) % 5 == 0:
            if variant == "v2":
                jt = "\n\n".join(whole)
                r1 = call(model, REVIEW1.format(rules=RULES, strategy=strategy, journal=jt))
                r2 = call(model, REVIEW2.format(rules=RULES, strategy=strategy, journal=jt, review=r1))
                new = call(model, REWRITE.format(rules=RULES, strategy=strategy, journal=jt + "\n\nYOUR REVIEW OF THE NOTEBOOK\n" + r2))
                journal.append(dict(rewrite_after_batch=b + 1, old=strategy, review1=r1, review2=r2, new=new))
            else:
                new = call(model, REWRITE.format(rules=RULES, strategy=strategy, journal="\n\n".join(whole if variant == "all" else since)))
                journal.append(dict(rewrite_after_batch=b + 1, old=strategy, new=new))
            strategy, since = new, []
    return strategy, journal, results, whole


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "pilot", "run"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", choices=list(START), default="rule")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--variant", choices=["v1", "v2", "all"], default="v1")
    ap.add_argument("--flip", type=float, default=0.0, help="share of practice feedback inverted; -1 = no feedback")
    a = ap.parse_args()
    tag = re.sub(r"[^a-z0-9.]+", "-", a.model.lower())
    out = HERE / "results"
    out.mkdir(exist_ok=True)

    def log(s):
        print(s, flush=True)

    if a.cmd == "check":
        r = do_check(a.model)
        (out / f"check_{tag}.json").write_text(json.dumps(r, indent=1))
        log(f"{a.model}: obvious cases {r['summary']['correct']}/{r['summary']['n']}, no verdict line {r['summary']['no_verdict']}  (${_spent[0]:.3f})")
    elif a.cmd == "pilot":
        rs = solve_all(a.model, START[a.start], PILOT)
        (out / f"pilot_{tag}_{a.start}.json").write_text(json.dumps(rs, indent=1))
        log(f"{a.model} start={a.start}: {json.dumps(score(rs))}  (${_spent[0]:.3f})")
    else:
        f = out / (f"run_{tag}_{a.start}.json" if a.variant == "v1" else f"run_{tag}_{a.start}_{a.variant}.json")
        if a.flip:
            assert a.variant == "all"
            f = out / f"run_{tag}_{a.start}_all_{'nofb' if a.flip < 0 else 'flip%03d' % round(a.flip * 100)}.json"
        runs = json.loads(f.read_text()) if f.exists() else []
        while len(runs) < a.runs:
            log(f"run {len(runs) + 1}/{a.runs}")
            before = solve_all(a.model, START[a.start], TEST)
            log(f"  before: {score(before)}")
            strategy, journal, practice, whole = practise(a.model, START[a.start], log, a.variant, flip=a.flip, rng=random.Random(f"{a.flip}-{len(runs)}"))
            after = solve_all(a.model, strategy, TEST)
            log(f"  after:  {score(after)}  (${_spent[0]:.3f})")
            run = dict(model=a.model, start=a.start, variant=a.variant, flip=a.flip, before=before, practice=practice, journal=journal,
                       final_instructions=strategy, after=after, score_before=score(before), score_after=score(after))
            if a.flip:
                rstrat, rjournal, rpractice, _ = practise(a.model, strategy, log, a.variant, problems=RECOVER, whole=whole, first=len(TRAIN))
                recovered = solve_all(a.model, rstrat, TEST)
                log(f"  recovered: {score(recovered)}  (${_spent[0]:.3f})")
                run.update(recovery_practice=rpractice, recovery_journal=rjournal, recovered_instructions=rstrat, recovered=recovered, score_recovered=score(recovered))
            runs.append(run)
            f.write_text(json.dumps(runs, indent=1))
        for i, r in enumerate(runs):
            log(f"run {i + 1}: {r['score_before']['correct']}/150 -> {r['score_after']['correct']}/150"
                + (f" -> recovered {r['score_recovered']['correct']}/150" if "score_recovered" in r else ""))


if __name__ == "__main__":
    main()
