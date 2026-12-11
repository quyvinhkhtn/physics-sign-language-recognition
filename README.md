# Synthetic trajectory classification benchmark for accessible physics education

## Scope and provenance
This repository contains a **new synthetic pilot** prepared for author review in connection with ICMMCS 2027 Paper 36. The code and documentation were prepared with AI assistance. The numerical trajectories are algorithmically generated and do not represent human sign language, authentic signer recordings, or student outcomes. The generator is a new design, not the original experiment's generator. The results do not reproduce the original paper's exact numerical results. The author must review and approve this package and confirm that its use complies with the conference's AI policy before public release or citation.

## Reproduce the experiment
Use Python with the versions specified in `requirements.txt`. In the extracted directory, run:

```sh
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_synthetic.py
python verify_results.py
```

The script overwrites the generated CSV outputs in its own directory. Preserve the deposited version if you want to compare outputs from another environment.

## Experimental configuration
- 12 artificial classes; frequencies 1.00–3.75 cycles per normalized observation window (step 0.25).
- 15 simulated identities, 12 repetitions per class and identity: 2,160 sequences, each with 30 time steps and four coordinate channels.
- Training: identities 0–9 (1,440 sequences); testing: identities 10–14 (720 sequences, 60 per class).
- Random Forest: 120 estimators, maximum depth 14, Gini criterion, generation/model seed 20261009.
- Four perturbations: circular time shifting, channel-wise scaling, offsets and Gaussian noise. All 16 combinations use matched draws within each seed. A separate mixed-class diagnostic preserves the original label for scoring only.
- Ten stress seeds (20261016–20261025); these vary transformations, not the fitted model or dataset.

## Files
| File | Description |
|---|---|
| `run_synthetic.py` | Full generator, fitting and evaluation code |
| `requirements.txt` | Pinned Python library versions |
| `synthetic_sequences.csv` | 2,160 sequences with sample ID, artificial class, synthetic identity, split and 120 numeric features |
| `frequencies.csv` | Class frequencies in cycles per normalized window |
| `primary_predictions.csv` | Predicted and reference labels for all 17 conditions at seed 20261016 |
| `primary_results.csv` | Metrics at the primary seed |
| `all_runs.csv` | All 170 condition/seed results |
| `stress_seed_summary.csv` | Mean and sample standard deviation for four metrics |
| `baseline_confusion.csv` | Baseline confusion matrix (rows actual, columns predicted) |
| `verify_results.py` | Checks split integrity and recalculates primary metrics from saved predictions |

The primary synthetic pilot achieved 100.00% baseline accuracy, 25.14% under temporal shifting alone, 26.67% under all four perturbations, and 16.25% original-label agreement under mixed-class inputs. These results are not evidence of authentic sign recognition accuracy or educational effectiveness.

## Release and citation
Before publishing, confirm authorship, permissions, appropriate licenses for code and data, conference requirements, and the final manuscript's correspondence with these outputs. Use the actual public repository URL or a registered version-specific DOI only after verifying access. Do not replace the original experiment's data silently.
