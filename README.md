# LRL: Linguistic Reinforcement Learning

A language model that improves by writing instructions for itself. No fine-tuning and no weight changes: the model
practises, reads its own wrong working, keeps a notebook, and rewrites a page of instructions that it then follows.

**Result (December 2026):** an 8-billion-parameter model, given the rules of a meeting-room task and no method,
went from 72% to 90–93% on 150 held-out problems after 100 practice problems. Ten runs from scratch, and all ten
improved. The full write-up, including every run and the limits, is in [PAPER.md](PAPER.md).

**Video (7 minutes):** [Can an AI learn from its own mistakes?](https://github.com/DRawson5570/lrl/releases/download/v2.0/can-an-ai-learn-from-its-own-mistakes.mp4)

## How it works

1. **Solve.** The model answers a batch of problems using its current instructions (empty at the start).
2. **Reflect.** It is shown which answers were wrong and its own working for each, and writes a notebook entry
   quoting the step that went wrong.
3. **Rewrite.** Every 50 problems it rewrites its instructions from the notebook.

What it learned is a page of plain text, so you can read it, check it, and correct it.

## Run it

```
export OPENROUTER_API_KEY=...
python3 lrl.py check --model mistralai/ministral-8b-2512                                      # does the model understand the task?
python3 lrl.py run   --model mistralai/ministral-8b-2512 --start blank --runs 5 --variant all  # the full-history experiment
```

Python 3.10 or later, standard library only. Five runs cost about 25 cents with this model.

## What is here

- `PAPER.md`: method, results for every run, what the notebooks show, and limits.
- `lrl.py`: the experiment, with the exact prompts.
- `problems.py`: the problem generator.
- `results/`: every answer, notebook entry and set of instructions from the ten reported runs, plus the pilot used
  to choose the model.

The first LRL paper and related work are in
[AI-Wisdom-Distillation](https://github.com/DRawson5570/AI-Wisdom-Distillation).
