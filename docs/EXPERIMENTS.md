# Experiments and closure

| Stage | Result and decision |
|---|---|
| SFT | M1 improved internal micro EX by +14.63 pp (95% CI +10.13 to +19.42). The project fixed M1 as champion before holdout evaluation. |
| DPO | M2 regressed on internal validation by −36.95 pp relative to M1 (95% CI −42.51 to −31.70). The comparison describes one configuration and seed under distinct budgets. |
| RL reward audits | Three reward versions were audited. A partial pilot made six updates. Known false positives, ambiguity and incomplete mutation-based qualification prevented a full run. There is no final M3. |
| Project holdout | M0 and M1 have complete sealed journals. M2 stopped after 580 commits. The prediction for case 581 remains sealed and unscored. H2 on the holdout is unmeasured. |

Reward audits distinguish agreement with a reference on an individual SQLite instance from sensitivity to deliberate SQL mutations across instances. These checks reveal examples of weak reward behavior. General SQL equivalence and improved post-training performance are separate hypotheses.

## Two infrastructure incidents

The first attempt recorded a gap of about 2 h 48 min between commits. Its system cause remains unknown. The sole continuation was closed before a new case committed. The watchdog measured its first inter-poll gap from before the structural verification, so the first check exceeded its 30-second threshold.

The historical supervisory charge was 14,615.84 s across the original and continuation attempts. Active GPU time is unknown. The unused 3,517.52 s is unavailable. The dual-model primary analysis used one CPU calculation and an independent statistical check on the same recorded outcomes. It preserved the original evaluation results and both PARTIAL conclusions.

The new reporting scope was recorded after the holdout opened and before its primary metrics were aggregated. It retained the preregistered H1 comparison and both full denominators. M2 was omitted for technical incompleteness, so the secondary holdout comparison and three-model-dependent stress panel remain unavailable. [Results and fingerprints](../results/summary.json)
