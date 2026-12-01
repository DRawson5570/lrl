# Linguistic Reinforcement Learning, v2: a small model writes its own instructions and improves on unseen problems

Douglas Rawson · December 2026

This is a re-run of the scheduling experiment in the first LRL paper
([LRL_PAPER.md](https://github.com/DRawson5570/AI-Wisdom-Distillation/blob/main/LRL_PAPER.md), November 2025),
with clearer prompts, corrected scoring, a balanced test set, and five repetitions of every condition.
All code, prompts, notebooks and answers are in this repository.

## Summary

A language model is given the rules of a task and no method for solving it. It answers problems, is told which
answers were wrong, is shown its own working for those answers, and writes a notebook entry about where the working
went wrong. Every 50 problems it rewrites its own instructions from the notebook. No weights change. The only thing
that changes is a page of text the model wrote and reads before each problem.

On a meeting-room task, an 8-billion-parameter model (Ministral 8B) went from **72% to 90–93%** correct on 150
held-out problems after 100 practice problems. The experiment was run ten times from scratch, five in each of two
memory conditions, and **all ten runs improved**, by 20 to 39 answers out of 150.

| Condition | Before practice (mean of 5) | After practice (mean of 5) | After, each run |
|---|---|---|---|
| A. Short memory | 107.6 / 150 (71.7%) | 135.4 / 150 (90.3%) | 134, 142, 135, 143, 123 |
| B. Full history | 108.2 / 150 (72.1%) | 139.6 / 150 (93.1%) | 142, 131, 137, 142, 146 |

Full history scored higher on average than short memory, but with five runs each the difference (4.2 answers) is
not distinguishable from run-to-run variation (one-sided permutation test, p = 0.21).

## 1. What changed from the first paper, and why

The first paper reported one run of `qwen2.5:7b` improving from 51.3% to 78.0%. Re-examining that run showed four
problems with the experiment. None of them is a problem with the idea.

1. **Scoring read the first 50 characters of each answer.** That model often opened with "NO" and concluded "YES".
   Scoring each answer by its final verdict gives 66% before and 85% after (99 and 127 of 150), not 51% and 78%.
2. **The test set was lopsided.** 132 of its 150 days fit, so answering "yes" to everything scored 88%, above the
   model's final score.
3. **The reflection step did not show the model its own working.** It saw which answers were wrong and had to guess
   why. Its first notebook entry concluded that the answer key was wrong.
4. **There was one run.** Nothing could be said about run-to-run variation.

Changes in this version:

- **The task prompt** spells out the time notation, states that a meeting ending at 11 and one starting at 11 do not
  clash, and asks for a last line reading `FINAL ANSWER: YES` or `FINAL ANSWER: NO`. Only that line is scored.
  An answer without it counts as wrong (4 of 3,000 test answers).
- **The test set is balanced:** 75 days that fit and 75 that do not, so "yes to everything" scores 50%.
- **The reflection prompt shows the model its full working** for each wrong answer and asks it to quote the step
  that went wrong.
- **The model starts with no instructions.** The first experiment handed it the counting rule. Here it gets the
  rules of the task only.
- **Every condition is run five times from scratch.**

## 2. The task

A problem is a list of meetings, each a whole-hour interval such as `[13-16]`, and a number of rooms. The question
is whether every meeting can be given a room to itself. The answer is yes exactly when the largest number of
meetings running at any one moment is no more than the number of rooms.

Problems are drawn with the generator from the first experiment (`problems.py`, unchanged): two to six meetings,
two to four rooms, start times from 9 to 15, lengths of one to three hours. Three disjoint sets are used: 150 test
problems, 100 practice problems, and 40 pilot problems. Test and practice are each half "fits", half "does not fit".

## 3. Method

One run is:

1. **Test, before.** 150 test problems with the starting instructions, which are empty.
2. **Practice.** 100 practice problems in batches of ten. After each batch the model is shown, for each problem, the
   correct answer and whether it was right, plus its own full working for every wrong answer. It writes a notebook
   entry: quote the step that went wrong, say what the wrong attempts have in common, say what to do differently.
3. **Rewrite.** After batches 5 and 10 the model rewrites its instructions from the notebook.
4. **Test, after.** The same 150 test problems with the final instructions. No test problem appears in practice.

Each run starts from scratch: empty instructions, empty notebook. Nothing carries over between runs.

Two memory conditions differ in one thing only:

- **A. Short memory.** A notebook entry is written from the last ten attempts alone. A rewrite reads the five newest
  entries.
- **B. Full history.** The model is shown its whole notebook so far when writing every entry and every rewrite.

The exact prompts are in `lrl.py` (`TASK`, `JOURNAL`, `REWRITE`).

### Setup

- Model: `mistralai/ministral-8b-2512` through OpenRouter, temperature 0.7, one user message per call, no system prompt.
- Date: 1 December 2026. Cost: $0.22 for the five short-memory runs, $0.24 for the five full-history runs.

### How the model and the starting condition were chosen

This was decided before the experiment and on separate data, and is reported so the reader can weigh it.

- **Understanding check.** Before any scoring, each candidate model was asked to restate the rules and to answer
  eight obvious cases three times. This checks that the prompt communicates the task; it was not tuned against
  experiment results.
- **Pilot.** Four small models answered the 40 pilot problems. Qwen 3.5 9B scored 40/40 and had nothing to learn.
  Llama 3.1 8B and Gemma 3 4B failed a third of the obvious cases. Ministral 8B passed all of them (24/24) and
  scored 32/40 with no instructions and 38/40 when handed the counting rule.
- **Choice.** Ministral 8B with no starting instructions was chosen because it understands the task and has room to
  improve. With the counting rule supplied it starts near ceiling. Files are in `results/model_selection/`.

## 4. Results

### Every run

Scores are correct answers out of 150. "Fit" and "no fit" are out of 75 each.

**A. Short memory**

| Run | Before | fit / no fit | After | fit / no fit | Gain |
|---|---|---|---|---|---|
| 1 | 105 | 64 / 41 | 134 | 71 / 63 | +29 |
| 2 | 115 | 69 / 46 | 142 | 70 / 72 | +27 |
| 3 | 111 | 67 / 44 | 135 | 62 / 73 | +24 |
| 4 | 104 | 72 / 32 | 143 | 72 / 71 | +39 |
| 5 | 103 | 70 / 33 | 123 | 70 / 53 | +20 |

**B. Full history**

| Run | Before | fit / no fit | After | fit / no fit | Gain |
|---|---|---|---|---|---|
| 1 | 108 | 71 / 37 | 142 | 70 / 72 | +34 |
| 2 | 110 | 72 / 38 | 131 | 59 / 72 | +21 |
| 3 | 105 | 72 / 33 | 137 | 66 / 71 | +32 |
| 4 | 108 | 68 / 40 | 142 | 72 / 70 | +34 |
| 5 | 110 | 70 / 40 | 146 | 73 / 73 | +36 |

### Where the gain came from

Before practice the model was right on about 93% of days that fit and about half of days that do not: it tended to
find a way to say yes. After practice, days that do not fit rose to 53–73 of 75 in condition A and 70–73 of 75 in
condition B. Days that fit stayed roughly level, with exceptions discussed below.

### Short memory against full history

Full history had the higher mean (139.6 against 135.4), the higher minimum (131 against 123), and the smaller
spread (standard deviation 5.8 against 8.0). With five runs per condition the two sets overlap, and a permutation
test on the means gives p = 0.21 one-sided. The supportable statement is that full history was not worse, and may
be better. The task leaves little headroom: condition A already averages 90%.

## 5. What the notebooks show

The observations below come from reading the notebooks and instructions in `results/`.

**The model identifies steps in its own working.** Full-history run 1, test problem
`[9-11], [13-16], [13-16], [13-14]` with 2 rooms, before practice:

> `[13-16] → Room 1 (14:00-16:00) [since Room 1 is free after 14:00]`

It moved the start of a meeting to make it fit, and answered yes. In practice, shown a similar error, its notebook
quotes its own line, marks it wrong, and writes: "both [13-15] meetings overlap entirely (13:00–15:00), so they
cannot share a room." It names the mistake: "Did not check all pairwise overlaps systematically."

**The lesson reaches the instructions.** That run's first rewrite contains "Identical meetings (e.g., [15-16]
appearing twice) require separate rooms" and "The maximum number of overlapping shaded regions at any point =
minimum rooms required." After practice, on the same test problem, it writes "The maximum number of overlapping
meetings at any point is 3" and answers no.

**Runs reach different methods.** Three of the ten runs wrote the counting rule (peak overlap against rooms) into
their final instructions, alongside an assignment step: short-memory runs 1 and 4 and full-history run 1. The other seven wrote only a procedure that
assigns meetings to rooms one at a time and answers no if one will not fit. Both methods are valid.

**The model can write a wrong lesson, and it costs answers.** Full-history run 2's final instructions say
"[9-10] and [10-11] cannot share a room because they share the moment 10:00", which contradicts the task rules.
That run fell from 72 to 59 on days that fit. Full-history run 3 states the boundary rule both ways in the same
page (72 to 66). Short-memory run 3 has a garbled version of it (67 to 62). These are the three runs that lost the
most on days that fit.

**Instructions are long.** Final instructions run from about 3,100 to 4,700 characters, written as step-by-step
procedures. Length was not penalised and is not counted against the result.

## 6. Limits

- **One model and one task.** Nothing here shows the result carries to other models or kinds of problem.
- **Same-kind generalisation only.** The test problems were never practised on, but they are drawn from the same
  distribution as the practice problems. Larger or longer schedules were not tested.
- **The final rewrite is never tried out.** The model rewrites its instructions after problem 100 and goes straight
  into the test, so an error introduced by the last rewrite cannot be caught. The wrong boundary rules above are
  consistent with this.
- **Two rewrites.** The model gets feedback on instructions it wrote for only 50 problems.
- **The memory comparison is underpowered.** Five runs per condition on a task near ceiling.
- **The model and starting condition were selected** with a pilot, as described in section 3.
- **Feedback includes the correct answers.** This is learning from labelled practice, with the lesson stored as
  text. It is not unsupervised.

## 7. Reproducing it

```
export OPENROUTER_API_KEY=...
python3 lrl.py check --model mistralai/ministral-8b-2512
python3 lrl.py run --model mistralai/ministral-8b-2512 --start blank --runs 5                 # A, short memory
python3 lrl.py run --model mistralai/ministral-8b-2512 --start blank --runs 5 --variant all   # B, full history
```

Model outputs are sampled, so scores will differ from run to run. `results/short_memory_5_runs.json` and
`results/full_history_5_runs.json` hold every answer, notebook entry and set of instructions from the runs
reported here.

`lrl.py` also contains a review-twice variant (`--variant v2`) and false-feedback options (`--flip`). Neither has
been run to completion and no result from them is reported.
