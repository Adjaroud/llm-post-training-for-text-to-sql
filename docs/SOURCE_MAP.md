# Research source map

| Component | Source | Use in this candidate |
|---|---|---|
| Dataset audit and physical schema | [audit](../sqlforge/audit.py), [schema view](../sqlforge/public_data_v1.py) | Historical audit and prompt/schema code. Historical data, prior review archives and exclusion lifecycle are private. |
| Guarded SQLite evaluation | [scorer](../sqlforge/scorer.py), [synthetic demo](../scripts/demo_scorer.py) | Original scoped, bounded worker. Run the fixed synthetic CPU demo from the candidate root. |
| Assistant masking and LoRA | [mask and batch construction](../sqlforge/sprint03a_data.py), [loss and adapter engine](../sqlforge/sprint03a_engine.py), [training loop](../sqlforge/sprint03b_train.py) | Historical source. Training needs the frozen CUDA environment, data, model cache and upstream review artifacts. |
| Checkpoint and curriculum | [checkpoint](../sqlforge/sprint03b_checkpoint.py), [preflight-limited data view](../sqlforge/public_sft_data_v1.py) | Original checkpoint implementation. The versioned view disables the named-database historical preflight. |
| DPO | [objective and engine](../sqlforge/sprint04a_dpo.py), [preference and cache checks](../sqlforge/public_dpo_checks_v1.py) | Historical engine and versioned extracts. Cache checks are tested on invented token records. |
| Reward qualification | [binary reward and mutation coverage](../sqlforge/public_reward_checks_v1.py) | Versioned extract with unchanged functions. The private reward corpus and optimizer are outside the candidate. |
| Statistical analysis | [historical metrics](../sqlforge/sprint05e_metrics.py), [public CPU reproduction](../scripts/reproduce_results.py) | Historical definitions and independent reimplementation on anonymous database totals. |

The module names `sprint02_data` and `sprint03b_data` are import compatibility shims for the two versioned views. Those views preserve the shared methods and fail closed at the two private entry points. The DPO and reward derivatives extract original function bodies and the constants they need. The candidate omits private runners, watchdog and internal packaging infrastructure. [Per-file sources and SHA-256 fingerprints](../results/source-map.json)
