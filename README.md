# synthetic-self-improve-rl

A Claude Code skill where **Claude designs the synthetic data, environment, and rewards to post-train a smaller model** — in a loop, until a wall-clock budget expires.

Claude reads the student's failure traces, writes a 500–1000 row generated dataset targeting them, wraps it as a [verifiers](https://github.com/PrimeIntellect-ai/verifiers) env that mirrors the hub env's parser/rubric/system prompt, trains 100 new steps via [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl), evals on the **real** held-out test, and loops. After the budget, two control runs check whether the lift replicates and beats real-only.

**Dataset-agnostic** — no domain assumptions hardcoded. Point `--hub-id` at any Prime hub env (math, code, QA, anything with a working verifiers rubric); the skill introspects it in Phase 1 and mirrors it thereafter.

## Example result

One demonstration run on `primeintellect/gsm8k` with the default student (`Qwen/Qwen3-0.6B`):

| arm                                                     | eval_acc on full hub test |
|---------------------------------------------------------|---------------------------|
| Real-data RL post-training (iter_0)                     | 0.7854                    |
| + iter_0 ckpt + ~700 generated rows mixed in            | **0.8158**                |

**+3.04pp** from the synthetic pass alone.

## Install

You need three things reachable from your shell — install however you prefer:

```bash
# uv (recommended):
uv add verifiers prime prime-rl

# pip:
pip install verifiers prime prime-rl

# local clones:
git clone https://github.com/PrimeIntellect-ai/verifiers.git && (cd verifiers && uv sync)
git clone https://github.com/PrimeIntellect-ai/prime-rl.git && (cd prime-rl && uv sync)
```

Drop the skill in:

```bash
git clone https://github.com/vivekvkashyap/synthetic-self-improve-rl.git /tmp/skill-src
cp -r /tmp/skill-src/.claude/skills/synthetic-self-improve-rl ~/.claude/skills/
```

Launch Claude Code, invoke `/synthetic-self-improve-rl <dataset>`. The skill auto-creates `./runs/` in cwd.

## Usage

```
/synthetic-self-improve-rl <dataset> [--model=<hf-id>] [--budget=10h] [--hub-id=<owner/env>] [--max-iters=15] [--batch-size=512] [--init-from=<path>]
```

Without `--init-from`, the skill runs **iter_0 itself** on the real dataset (Phase 2B) using the canonical `<PRIME_RL_DIR>/configs/<dataset>/rl.toml`, then starts the generation loop. With `--init-from`, Phase 2 is skipped and the prior run's checkpoint + eval are reused.

| flag | default | meaning |
|------|---------|---------|
| `--model` | `Qwen/Qwen3-0.6B` | HuggingFace model id for the student. |
| `--budget` | `10h` | Wall-clock cap for the generation loop. Phase 4 (control runs) runs **after** on its own time. |
| `--max-iters` | `15` | Cap on total iters incl. iter_0. |
| `--hub-id` | `primeintellect/<dataset>` | Prime hub slug for the real eval env. |
| `--batch-size` | `512` | Total rollouts/step. Below 16 unique prompts/step collapses GRPO. |
| `--init-from` | unset | Path to a prior training run dir to reuse as iter_0. |

## What the loop does

```
Phase 1  verify hub env + introspect rubric/parser/system_prompt → hub_env.json
Phase 2  iter_0 = real-data RL post-training (or inherited via --init-from)
Phase 3  loop until budget/iters:
         3a  weakness analysis from train rollouts (never eval rollouts)
         3b  500-1000 rows from gen_dataset.py (templates + solvers + self-check)
         3c  env package mirroring the hub stack
         3d  rl.toml resuming from iter_0; train 100 new steps
         3e  parse eval; update metrics.json + scratchpad.md
         3f  /compact + continue (no early stop)
Phase 4  best-replay-from-iter_0 + real+best-from-base (full-split eval)
Phase 5  summary + best_iter.json
```

Full procedure, gates, and hard rules in [`SKILL.md`](.claude/skills/synthetic-self-improve-rl/SKILL.md).

## License

MIT.
