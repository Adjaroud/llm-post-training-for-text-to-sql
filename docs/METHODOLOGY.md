# Methodology

## Data and prompting

The database split has 119 fit databases with 5,890 scorable cases, 21 validation databases with 1,107 scorable cases, and 20 holdout databases with 1,034 scorable cases. Three training-source reference queries were excluded by the historical audit, two in fit and one in validation. The holdout has zero exclusions. Spider 1.0 public dev serves as the project holdout.

Prompts use the physical SQLite schema and the native Qwen chat template. The selected evaluation configuration uses greedy decoding, 4,096 context tokens and a 160-token output cap. Cases rejected by context or output limits remain in the denominator.

## Parameter-efficient training

M0 is the frozen FP16 Qwen base. M1 adds FP32 rank-8 LoRA matrices. The causal targets mask the system, user and prompt tokens. Supervision covers the SQL completion and assistant EOS. The implementation checks prompt boundaries, weights accumulation by assistant-token counts and persists a checkpoint cursor, RNG state and hash-bound provenance.

DPO compares the policy margin between chosen and rejected answers against the corresponding frozen M1 reference margin. The quality checks consider semantically weak and inconclusive preferences. The cache validation links reference probabilities to ordered pair IDs, token labels, lengths and numeric checks. M2 represents the historical DPO run.

The RL investigation treated execution reward as a hypothesis to audit. A plausible wrong query can agree with gold on one instance. Counterfactual databases and SQL mutations probe whether known mistakes are distinguishable. Reward quality remained insufficient for a full run.

## Evaluation and inference scope

`sqlite-ex-v1` compares result multisets, retaining duplicates and NULLs, and compares row order when the reference has a top-level ORDER BY. A separate worker opens scoped SQLite files read-only, authorizes a restricted set of operations and applies execution and result limits. The published demo exercises this worker on invented data. Its inputs are fixed.

Micro EX weights examples equally. Macro EX averages database accuracies equally. H1 uses exact paired identities and draws twenty databases with replacement per replicate. Each draw retains the complete matched cluster. The 95% interval uses linear 2.5th and 97.5th percentiles over 10,000 replicates, with seed 42. A positive conclusion requires a positive micro delta and a positive lower bound. A negative delta and a negative upper bound indicate regression. Other cases are inconclusive.

The public CPU script starts with paired database totals in the historical lexical order. The group labels are anonymous. The script reconstructs the paired cells and recomputes both deltas and intervals. [Results summary](../results/summary.json) · [Anonymous groups](../results/paired-groups.json)
