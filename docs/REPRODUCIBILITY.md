# Reproducibility

## Local CPU review

From the repository root, use Python 3.14 with its standard SQLite module. The commands need no installation, credentials, data download or GPU.

```text
python scripts/reproduce_results.py
python scripts/demo_scorer.py
python -B -m unittest discover -s tests_public
```

The first command verifies the group-file digest, denominator, cohort size, paired cells, macro and micro metrics and seeded percentile intervals. Floating-point comparisons use a tolerance of 10⁻¹². The scorer demo uses temporary invented rows and prints four actual status outcomes. `MANIFEST_PUBLIC.sha256` covers the candidate files, excluding the manifest itself. The public suite checks the standard-library commands, research imports and relative documentation links. The GitHub Actions CPU workflow targets Windows and Ubuntu on Python 3.14.

## Historical research environment

The sealed Windows environment used Python 3.14.7, PyTorch 2.15.0+cu132, Transformers 5.27.0, PEFT 0.22.0, Accelerate 1.16.0, safetensors 0.8.0, huggingface-hub 2.7.0, tokenizers 0.23.3, NumPy 2.5.5 and psutil 7.2.2. It used the Qwen2.5-Coder-0.5B-Instruct revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. See [upstream sources and rights](ATTRIBUTION.md).

The original research workflow verifies the data and model fingerprints, prepares split and reference audit artifacts, trains and seals M1, audits DPO preferences and cache identity, and records scoped SQLite evaluation outcomes. That workflow requires local Spider files, the model cache, adapters, masks, preference material, prior audit archives and execution receipts. Those inputs are outside this candidate. The selected research modules preserve algorithm implementations and dependency paths. The two versioned data views disable the private preflights that depend on named database fixtures. Public commands stop at aggregate reproduction and synthetic scoring. [Research source map](SOURCE_MAP.md)

S06D passed 213/213 historical tests on Windows. The S07 replay passed 212/213, with the documented intermittent Windows watchdog failure. The public suite passed 16/16 on Windows in S07 and 16/16 under Linux with Python 3.12.16 in the independent review. The publication check passed 16/16 locally on Windows. A historical Linux review reported a POSIX S05C issue and a nonblocking lock error in 06B dispatch. The Windows watchdog is outside the public quickstart. [Limitations](LIMITATIONS.md)
