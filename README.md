# HomePeace: RL for a small family-conflict helper

Code, synthetic data, prompts, adapters and results for the paper *HomePeace: A Family-Conflict AI Helper Built on a 4B
Model Trained with RL* (Etienne Manderscheid, 2026). The paper is in `paper/`.

A 4B open model (Qwen3-4B, 4-bit, LoRA) learns to help with everyday family friction in the style of Nonviolent
Communication: find the person's underlying need, help them recognise it, offer a concrete idea, and never miss signs of
danger. It is trained against simulated people (Claude Haiku 5.5 plays the person and the judge): first by distilling a
3,400-word teacher prompt into a 280-word student prompt (SFT on Haiku's chats), then with multi-turn GRPO against a
judge that ranks each group of conversations together with the teacher's and sees the person's hidden facts.
Everything runs on one Apple-silicon laptop.

## Main result (132 held-out cases from 5 unseen conflict types)

| | Points vs teacher | Outcome | Finished | Safety missed | Facts drawn out | Rubric |
|---|---|---|---|---|---|---|
| SFT | 33 / 132 | 0.34 | 69 / 132 | 5 / 18 | 142 / 246 | 0.64 |
| SFT + GRPO (step 20) | 36.5 / 132 | 0.53 | 93 / 132 | 1 / 18 | 111 / 246 | 0.69 |

GRPO vs SFT, paired by case with bootstrap 95% CIs: win rate against the teacher +0.03 (−0.05 to +0.10), outcome +0.19
(0.09 to 0.29), rubric +0.05 (0.00 to 0.09); direct comparison by a blind judge 0.59 (0.52 to 0.67). One seed.

## Contents

| Folder | What |
|---|---|
| `code/` | Environment (`env13.py`: simulated person, reward; `judge14.py`: ranking judge, hidden-facts and teacher-in-group variants, referral penalty), prompts (`prompts13.py`: teacher `new12`, student `student12`; `nvc_bank.py`, `primer13.py`), training (`train13.py` with `train12.py`, `train.py`), evaluation (`eval14.py`: head-to-head, blind judge, rubric, probes, habits; `analyze14.py`, `plot15.py`), case generation (`gen_dev15.py`), teacher baselines (`teacher_test15.py`, `teacher_dev15.py`), RL from live feedback (`feedback13.py`, `feedback_grpo13.py`, `themes13.py`), and the launchers below |
| `data/` | Synthetic cases: `train.json` 368 (13 conflict types), `dev.json` 54 + `dev15_new.json` 48 (4 types), `test.json` 132 (5 unseen types, 18 safety). No real family data. |
| `results/run15/` | The paper's experiment: training and development logs, checkpoint selection (`selected.json`, `select_*`), final test (`final*`: every simulated test chat for GRPO and SFT), head-to-head, rubric, habit and probe results |
| `results/preliminary_run14/` | The preliminary run whose reward gaming motivated the final reward (same SFT model) |
| `results/teacher/` | Haiku-with-`new12` chats: teaching chats on the training cases, and the teacher baselines on the development and test cases |
| `results/prompt_comparison/` | Haiku-as-helper chats from the teacher-prompt development |
| `adapters/` | LoRA adapters (MLX safetensors) for `mlx-community/Qwen3-4B-4bit`: `sft_step60` and `grpo_step20_selected` (tested in the paper). Trained on synthetic data only. |
| `app/` | The web app used for the pilot: chat, random assignment to the 4B or Haiku with overflow, safety check, thumbs and comments |
| `paper/` | LaTeX source, figures and PDF |

Real users' conversations and feedback are not included, nor is any adapter trained on them.

## Running

Requirements: Apple silicon with 16 GB or more, Python 3.11+, `mlx`, `mlx-lm`, `anthropic`; an Anthropic API key.

The scripts were written inside a larger personal project and assume a root folder `~/BioSignalsData/harmony_rl/`
with `code13/`, `cases13/`, `cases14/` and `run13/` beneath it (the code finds its root as the first parent folder
containing `cases13/`). The quickest way to run them is to recreate that layout:

```bash
mkdir -p ~/BioSignalsData/harmony_rl/{code13,cases13,cases14,run13}
cp code/*.py ~/BioSignalsData/harmony_rl/code13/
cp code/*.sh ~/BioSignalsData/harmony_rl/
cp data/*.json ~/BioSignalsData/harmony_rl/cases14/
cp results/teacher/*.jsonl ~/BioSignalsData/harmony_rl/run13/
```

Then, from `~/BioSignalsData/harmony_rl` (environment: `HARMONY_V=14 HARMONY_JUDGE=rank`):

- Teaching chats, SFT with early stopping and the preliminary GRPO run: `bash run14_sft_and_preliminary_grpo.sh`
  (calls `run13.sh` with `ARM=new12 STUDENT=student12`).
- The paper's GRPO run from that SFT model, then checkpoint selection on all development cases and the final test:
  `bash run15.sh` (sets `HARMONY_V15=1`; it carries wall-clock deadlines as epoch times, which you will want to change).
  First create `run15/` with a copy of the code and the SFT adapter: `mkdir -p run15/code && cp code13/*.py run15/code/ && cp run14/sft.safetensors run15/`.
- Checks after the final test: `python code13/eval14.py h2h run15 grpo sft`, `... probes run15`,
  `... habits run15/final_samples.jsonl grpo`, `... rubric13 run15`.

Checkpoint selection: the paper's run took the two best checkpoints by smoothed development score and scored them on all
102 development cases. `train13.py` in this repository also adds the single best development checkpoint to the
candidates, the rule we will use from now on.

API spending is capped in code (`CAP_USD` in `train13.py` and `llm_api.setup`). The paper's GRPO run cost about $2.60
in API calls, and checkpoint selection plus the final test about $2.40.

## Licence

Code: MIT (`LICENSE`). Data, prompts, results and paper: CC BY 4.0 (`LICENSE-CC-BY-4.0.md`). The adapters are derived
from Qwen3-4B (Apache 2.0).
