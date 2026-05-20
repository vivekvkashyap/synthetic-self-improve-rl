# synthetic-self-improve-rl

A Claude Code skill where **Claude designs the synthetic data, environment, and rewards to post-train a smaller model** — in a loop, until a wall-clock budget expires.

Claude (teacher) post-trains a student model on a real dataset via [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl), reads its failure traces from the train rollouts, then writes:

- a 500–1000 row **synthetic dataset** targeting the model's weaknesses (parametrized templates, deterministic solvers, self-verified)
- a [verifiers](https://github.com/PrimeIntellect-ai/verifiers) **environment** wrapping that data, mirroring the hub env's parser + rubric + system prompt
- a fresh `rl.toml` that resumes from the iter_0 checkpoint

Then re-trains, evals on the **real** held-out test split, and loops. The teacher tracks what's working in a cross-iter scratchpad. After the budget, two control runs (best-only vs. real+best mix) are compared against the real-data baseline.

## Example result

The skill is dataset-agnostic — it works on any environment published on the Prime hub (`primeintellect/<dataset>`). The chart below is one demonstration run on `primeintellect/gsm8k` with the default student (`Qwen/Qwen3-0.6B`):

| arm                                                             | eval_acc on full hub test split |
|-----------------------------------------------------------------|---------------------------------|
| Real-data RL post-training (iter_0 baseline)                    | 0.7854                          |
| + resume from iter_0 ckpt with ~700 generated rows mixed in     | **0.8158**                      |

**+3.04pp** from the synthetic pass alone. Other hub envs (code, multi-hop QA, anything with a working verifiers rubric) follow the same loop with no skill-side changes — point `--hub-id` at the env you want and the teacher introspects it in Phase 1.

## What you need

This skill orchestrates two external dependencies. Install them however you prefer (`uv add`, `pip install`, local clone with `uv sync` — all equivalent):

1. [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) — environment + reward authoring (`vf.SingleTurnEnv`, the Rubric/Parser of whatever domain your env targets, `prime env install`).
2. [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl) — RL training + eval runner (`rl @ rl.toml` / `uv run rl @ rl.toml`).

Plus:

- [Claude Code](https://claude.com/claude-code) (the harness that runs the skill).
- A GPU host with the dependencies each package expects (`uv`, CUDA, etc.).
- A target environment published on the Prime hub — pass it as `--hub-id=primeintellect/<your-env>`. The skill verifies this exists and introspects its rubric/parser/system_prompt in Phase 1; missing → it stops cleanly.

## Install

You need three things reachable from your shell: the `verifiers` Python package, the `prime` CLI, and the `rl` CLI from `prime-rl`.

```bash
# Option A — uv project (recommended; prime-rl is built around uv):
mkdir -p ~/synthetic-self-improve-rl && cd ~/synthetic-self-improve-rl
uv init
uv add verifiers prime prime-rl

# Option B — pip / venv / conda:
pip install verifiers prime prime-rl

# Option C — local clones (also fine):
git clone https://github.com/PrimeIntellect-ai/verifiers.git && (cd verifiers && uv sync)
git clone https://github.com/PrimeIntellect-ai/prime-rl.git && (cd prime-rl && uv sync)

# Drop the skill into your Claude Code skills dir (one-time):
git clone https://github.com/vivekvkashyap/synthetic-self-improve-rl.git /tmp/skill-src
cp -r /tmp/skill-src/.claude/skills/synthetic-self-improve-rl ~/.claude/skills/

# Launch Claude Code from your workspace dir and invoke:
#   /synthetic-self-improve-rl <your-dataset>
# The skill creates ./runs/ in cwd on its own.
```

The skill assumes `verifiers` and `prime-rl` are already importable / on PATH. No path configuration, no `sed`, no env vars. The runs directory is auto-created at `./runs/` in whichever cwd you launched Claude Code from.

## Usage

```
/synthetic-self-improve-rl <dataset>
```

The user picks **which hub env to train on**. Pass the dataset name as the positional arg (the skill defaults `--hub-id` to `primeintellect/<dataset>`, or override). The skill makes zero domain assumptions — whatever rubric / parser / system_prompt / answer format that hub env defines is what gets mirrored throughout.

Default flow with **no `--init-from`**: the skill runs its own **iter_0 real-data training** (Phase 2B) — it locates the canonical `<PRIME_RL_DIR>/configs/<dataset>/rl.toml` config, trains the student on the real dataset for 100 steps, evals on the hub env, then begins Phase 3 (generation loop) using iter_0's checkpoint as the anchor.

If you've already done the real-data training in a prior run, pass `--init-from=<path>` and Phase 2 is skipped — that run's checkpoint + traces + eval are reused as iter_0.

Common flags:

```
/synthetic-self-improve-rl <dataset> --budget=24h --max-iters=15 --batch-size=512
/synthetic-self-improve-rl <dataset> --model=Qwen/Qwen3-1.7B            # different student
/synthetic-self-improve-rl <dataset> --init-from=/path/to/prior/run     # skip iter_0
/synthetic-self-improve-rl <dataset> --hub-id=<owner/env>               # explicit hub slug
```

| flag | default | meaning |
|------|---------|---------|
| `--model` | `Qwen/Qwen3-0.6B` | HuggingFace model id for the student. Used verbatim in `[model] name` and the `--model.name` CLI flag. |
| `--budget` | `10h` | Wall-clock cap for Phase 3 (the synth loop). Phase 4 (control runs) runs **after** the budget on its own time. |
| `--max-iters` | `15` | Cap on total iters incl. iter_0. Loop ends on whichever fires first (budget or max_iters). |
| `--hub-id` | `primeintellect/<dataset>` | Prime hub slug for the real eval env. |
| `--batch-size` | `512` | Total rollouts/step (NOT unique prompts) across every training run. With `rollouts_per_example=16`: 32 unique × 16. Below 16 unique prompts/step collapses GRPO. |
| `--init-from` | unset | Path to a prior training run dir — reuses its checkpoint + traces + eval as iter_0 (skips Phase 2). |

## What the loop does

```
Phase 1  hub env exists? if not, stop.
Phase 2  iter_0 baseline:
  2A    if --init-from: reuse prior run's checkpoint + eval (symlinks; no GPU spent).
  2B    otherwise: train iter_0 on real data via the canonical config, eval on hub.
Phase 3  loop until budget/iters expire:
  3a    weakness analysis — read iter_{N-1} train rollouts (low-reward only); never eval rollouts.
  3b    generate 500-1000 rows via gen_dataset.py (parametrized templates, deterministic
        solvers, round-trip self-check); 4 pillars + ≥30% skeleton-paraphrases.
  3c    author a verifiers env that mirrors the hub env's parser + rubric + system_prompt.
  3d    write rl.toml resuming from iter_0 ckpt; train 100 new steps.
  3e    parse eval; append to metrics.json; update scratchpad.md.
  3f    /compact and continue (no early stop on teacher judgment).
Phase 4  AFTER budget — two comparison runs:
  Run A   best dataset re-trained from iter_0 (does the lift replicate?)
  Run B   real + best mixed, from base ckpt (does it beat real-only?)
Phase 5  finalize — summary table + best_iter.json.
```

Phase 1 introspects the hub env (`load_environment("<hub-id>")`) and records its Env class, Parser class, Rubric class, and system prompt into `hub_env.json`. Every later phase reads from there — nothing about the dataset's domain (math, code, QA, …) is hardcoded in the skill.

## Run artifact layout

```
runs/<dataset>-<UTC-ts>/
├── run.json                  start_ts, budget, status, compact_warnings
├── hub_env.json              Phase-1 introspection: hub env's classes + system prompt
├── metrics.json              per-iter eval_acc + train reward
├── scratchpad.md             cross-iter narrative (what worked, what didn't)
├── best_iter.json            chosen recipe for Phase 4
├── iter_0/                   real-data baseline (trained in 2B or inherited via 2A)
│   ├── rl.toml
│   ├── prime_out/            prime-rl --output-dir target
│   └── eval_summary.json
├── iter_1/ ... iter_N/       generated iterations
│   ├── weakness_report.md    teacher's analysis of iter_{N-1} failures
│   ├── gen_dataset.py        parametrized generator (NOT hand-typed)
│   ├── dataset.jsonl         emitted rows
│   ├── <dataset>_iter_N/     installable verifiers env package
│   ├── rl.toml               resume from iter_0 ckpt
│   ├── prime_out/
│   ├── train.log
│   └── eval_summary.json
├── run_a_best_from_iter0/
└── run_b_combined_from_base/
```

## Non-negotiables (excerpt from SKILL.md)

1. **The teacher never reads eval rollout content.** Only `eval_acc` aggregates. Per-row prompts/completions/answers in `eval_rollouts.jsonl` are off-limits at every phase, even if you explicitly ask.
2. **No reward hacking.** The generated env mirrors the hub env's parser + rubric exactly. Auxiliary rewards ≤0.2 weight each, ≤0.3 total.
3. **No garbage data.** Every row is generated by a Python script with parametrized templates + deterministic solvers + round-trip self-checks against the hub parser. Hand-typing rows is forbidden — real runs hit context-window exhaustion that way.
4. **Dataset-agnostic.** No domain assumptions hardcoded. Whatever rubric / parser / system prompt / answer format the user's `<hub-id>` env uses, the skill discovers in Phase 1 and mirrors thereafter.
5. **`max_steps` is absolute in prime-rl, not a delta.** iter_N resuming from iter_0 step F → `max_steps = F + 100`.
6. **Never monitor training with `tail -f | grep`.** prime-rl's completion phrase doesn't match common regex patterns; a real run wedged 8h on exactly that. The skill uses a file/process polling loop instead.

Full list at the top of `SKILL.md`.

## Built on

- [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) — env + reward authoring (Prime Intellect)
- [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl) — GRPO trainer (Prime Intellect)
- [Claude Code](https://claude.com/claude-code) — the harness Claude runs in

## License

MIT. See `LICENSE`.
