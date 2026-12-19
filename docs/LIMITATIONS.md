# Limitations

- The project holdout is Spider 1.0 public dev. Its databases were unseen in the project fit and selection splits. Exposure during base-model pretraining is unknown.
- The internal validation set informed the choice of M1. The experiments use one training seed and different budgets. The internal DPO regression describes the observed run.
- Local execution agreement can be accidental. The scorer uses SQLite semantics, compares duplicates and NULLs, and follows reference ordering. This supports evaluation on the supplied instance.
- Database bootstrap intervals describe variability among evaluated databases. Variability across training runs is unmeasured.
- The full holdout panel remains partial. H2 is unmeasured, H3 is untested, and the stress panel did not run. The decision to close the two-model primary comparison was made after opening the holdout and before primary aggregation.
- The CPU script reproduces the aggregate statistics. Original per-case receipts, input text, the training cache and learned parameters are outside the candidate.
- Peak VRAM and generation latency describe the historical local hardware and configuration. Supervision wall time includes interruptions and is distinct from active GPU time.
