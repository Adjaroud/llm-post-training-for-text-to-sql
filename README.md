# LLM Post-Training for Text-to-SQL: SFT, DPO and Reward Evaluation

SQLForge studies Text-to-SQL post-training and evaluation on an RTX 3050 Laptop GPU with 4 GiB of VRAM. A rank-8 supervised LoRA improved local execution accuracy from **41.49% to 55.32%** on the project holdout. The paired gain was **+13.83 percentage points** (95% database-cluster CI **+8.73 to +19.28**, 1,034 cases across 20 databases unseen in project training). This is the prespecified primary H1 result.

![Internal validation and project-holdout execution accuracy](assets/ex-primary.svg)

## Results

| Model | Internal validation micro EX | Project holdout micro EX | Holdout macro EX |
|---|---:|---:|---:|
| M0 · frozen Qwen2.5-Coder-0.5B-Instruct | 474/1,107 · 42.82% | 429/1,034 · 41.49% | 42.12% |
| M1 · M0 + supervised LoRA | 636/1,107 · 57.45% | 572/1,034 · 55.32% | 59.52% |
| M2 · historical DPO starting from M1 | 227/1,107 · 20.51% | N/A · technical stop at 580/1,034 | N/A |

M1 gained 212 cases and lost 69. Both models were correct on 360 cases and incorrect on 393. Accuracy improved on 16 of 20 databases, declined on three, and held steady on one. Unknown or ambiguous columns fell from 368 to 214, and executable outputs rose from 61.03% to 77.85%. Parse rate slipped from 99.90% to 99.61%. Median generation latency rose from 0.61 s to 0.96 s (p95 1.62 s to 2.82 s).

M1 was designated before holdout evaluation. H1 is complete and the full panel remains **PARTIAL**. The project scoped its analysis to the two completed models through a documented post-opening amendment made before H1 aggregation. The historical DPO run regressed on internal validation. Holdout H2 remains unmeasured, RL hypothesis H3 remains untested, and the stress panel did not run. [Experiment record](docs/EXPERIMENTS.md) · [Paired interval](assets/h1-interval.svg)

The holdout is Spider 1.0 public dev, with local `sqlite-ex-v1` execution accuracy. Official Spider test, exact match and test-suite scores are outside this evaluation.

## CPU quickstart

Run from the repository root with Python 3.14. The three commands use the standard library.

```text
python scripts/reproduce_results.py
python scripts/demo_scorer.py
python -B -m unittest discover -s tests_public
```

The reproduction checks the sealed primary statistics using aggregate counts for 20 databases, without database names. The demo creates an invented SQLite database and checks a correct query, a mismatch and two rejected statements. Both commands run offline and perform zero model inference. [Reproduction guide](docs/REPRODUCIBILITY.md)

## Approach

The pipeline keeps fit, validation and holdout databases disjoint. It renders physical SQLite schemas for the native Qwen chat template, masks non-assistant tokens in the supervised objective, and trains FP32 rank-8 LoRA parameters on an FP16 base. The DPO branch audits preference quality and binds cached M1 reference log probabilities to masked tokens and model identity. The RL branch audits execution rewards against counterexamples and mutations before allowing more training. Evaluation uses a bounded, read-only SQLite worker and paired database-level resampling.

M1 trained **1,081,344 LoRA parameters**, or **0.219% of the 494,032,768 frozen base parameters**. One epoch covered 5,890 fit examples and 737 updates. The historical SFT step timer recorded 1,841.05 s and a 2.19 GiB peak of reserved GPU memory during training.

## Review and limitations

S06D passed 213/213 historical tests on Windows. The S07 replay passed 212/213, with the documented intermittent Windows watchdog failure. The public suite passed 16/16 on Windows in S07 and 16/16 in the independent Linux review with Python 3.12.16. The publication check passed 16/16 locally on Windows. The GitHub Actions workflow runs the public CPU checks on Windows and Ubuntu with Python 3.14.

The experiment uses one seed, an internal selection set and unequal training budgets. Database-cluster intervals describe uncertainty across evaluated databases. Pretraining exposure is unknown and result equality on one SQLite instance is limited evidence of SQL equivalence.

[Methods](docs/METHODOLOGY.md) · [Limitations](docs/LIMITATIONS.md) · [Research source map](docs/SOURCE_MAP.md) · [Attribution and release status](docs/ATTRIBUTION.md) · [Machine-readable results](results/summary.json) · [MIT License](LICENSE)
