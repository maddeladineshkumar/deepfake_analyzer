# Stage 4F · Mixed-speech diagnostics

**Keep the Stage 4E ensemble in evaluation.** On the English Dawn Chorus mixtures, the detector missed 150 of 156 synthetic clips. The same detector missed 50 when given the isolated foreground. Both tests used the same center window and frozen threshold.

## What changed after mixing?

| Input | Fakes detected | Genuine clips flagged | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|
| Isolated foreground | 106/156 | 1/294 | 83.80% | 0.9971 |
| Mixture | 6/156 | 1/294 | 51.75% | 0.7389 |

Of the 106 detections, 101 disappeared after mixing. One previously missed clip became a detection. The fall in ROC-AUC shows that the model also lost the ability to rank synthetic speech above genuine speech. Moving the threshold alone cannot restore that ranking.

The mean synthetic decision margin fell by 3.97 units. The AASIST4 score family contributed −3.98 units, MMS −0.25, Arena +0.17 and acoustic features +0.09. These contributions come from substituting four groups of inputs to the frozen classifier and averaging across substitution orders. They explain the score change within this classifier. Removing AASIST4 would require a separate evaluation.

[Model comparisons](models.csv) · [Paired score contributions](contributions.csv)

## Can a different window recover detections?

Taking the maximum score across the start, center and end detected 28 of 156 fakes with four false alarms. That leaves 128 synthetic clips below the original cutoff in all three windows.

A separate three-fold experiment estimated thresholds on other speakers, targeting 5% false alarms on the training folds. The table shows held-out results. Only seven synthetic speaker IDs were available.

| Stage 4E score | Fakes detected | False alarms | Balanced accuracy |
|---|---:|---:|---:|
| Center | 30/156 | 14/294 | 57.23% |
| Three-window mean | 62/156 | 17/294 | 66.98% |
| Three-window maximum | 54/156 | 23/294 | 63.40% |

The mean recovered more detections, but still missed 94 fakes. Test foreground enhancement against the original mixtures on fresh speakers before changing the application. The supplied isolated tracks provide a reference for that experiment.

[Fixed-cutoff pooling](pooling.csv) · [Speaker-separated results](speaker_cv.csv)

## Four-language transmission controls

The 14 simulated conditions reuse the same 800 recordings, with 100 genuine and 100 synthetic clips per language. Each condition receives equal weight. These results measure transmission robustness. The paired mixed-speech experiment covers English only, and neither panel establishes accuracy on received multilingual WhatsApp voice notes.

| Language | Stage 4C balanced accuracy | Stage 4E balanced accuracy | Stage 4E false alarm rate | Stage 4E miss rate |
|---|---:|---:|---:|---:|
| English | 82.14% | 95.50% | 5.14% | 3.86% |
| Hindi | 84.32% | 98.68% | 2.57% | 0.07% |
| Tamil | 86.21% | 99.36% | 1.29% | 0.00% |
| Telugu | 87.64% | 96.93% | 2.86% | 3.29% |

[Language means](languages.csv) · [All stress conditions](stress.csv)

## Reproduce the audit

Use the [Stage 4F notebook](../../tools/stage4f_cpu_diagnostics_kaggle.ipynb) with CPU only and Internet off. The first cell lists the three required private outputs. The run replayed 17,315 decisions and matched all 450 center pairs from [Dawn Chorus](https://huggingface.co/datasets/ai-coustics/dawn_chorus_en). It excluded 145 silent foreground windows from paired comparisons, retaining 1,205 pairs.

The CSV files contain aggregate results from the verified Kaggle archive. In the model columns, `margin` denotes Stage 4E and `prior` denotes Stage 4C. In the paired analysis, `y=1` denotes synthetic speech. Rates are fractions. The audit did not update model weights or application defaults.
