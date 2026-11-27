# Quantitative Wake-Word Evaluation Report (`bot clip that`)

- **Calibrated Decision Threshold:** `0.890`
- **Total Evaluated Clips:** 377 (179 positive, 198 negative)
- **Streaming Mean Chunk Latency (100 ms input):** `1.646 ms` (P95: `3.192 ms`, RTF: `0.0165x`)
- **Continuous Negative Stream False Alarm Rate (Group Negatives):** `0` triggers over `882.0s` (`0.00 FP/hr`)
- **E5 Open-Set Held-Out False Alarm Rate (Unseen Speech/Music/Noise):** `1` triggers over `3.21 hours` (**`0.31 FP/hr`**, window FAR `0.004%`)

## 1. Baseline & Experimental Conditions (PDF Section 12–13)

| Experiment | Condition | Accuracy | Precision | Recall | F1 | FRR | FAR | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Clean Speech | 100.0% | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% | 1.000 |
| E2 (Noise) | SNR_20dB | 98.4% | 100.0% | 96.7% | 0.983 | 3.4% | 0.0% | 0.999 |
| E2 (Noise) | SNR_10dB | 90.7% | 100.0% | 80.5% | 0.892 | 19.6% | 0.0% | 0.997 |
| E2 (Noise) | SNR_5dB | 81.4% | 100.0% | 60.9% | 0.757 | 39.1% | 0.0% | 0.959 |
| E3 (Acoustic) | Quiet_0.35x | 100.0% | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% | 1.000 |
| E3 (Acoustic) | Loud_1.40x | 100.0% | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% | 1.000 |
| E3 (Acoustic) | Slow_0.88x | 96.5% | 99.4% | 93.3% | 0.963 | 6.7% | 0.5% | 0.999 |
| E3 (Acoustic) | Fast_1.12x | 98.7% | 100.0% | 97.2% | 0.986 | 2.8% | 0.0% | 1.000 |

### Baseline Confusion Matrix

| | Predicted Positive | Predicted Negative |
|---|---:|---:|
| **Actual Positive (`bot clip that`)** | 179 (TP) | 0 (FN) |
| **Actual Negative (Speech / Noise)** | 0 (FP) | 198 (TN) |

## 2. E1 — Speaker-Independent Leave-One-Speaker-Out (LOSO) Results

- **Mean Unseen-Speaker Accuracy:** `93.3%` | **Mean F1:** `0.925` | **Mean FRR:** `11.6%` | **Mean FAR:** `2.3%`

| Fold | Held-Out Speaker | Samples | Accuracy | F1 | FRR | FAR | ROC-AUC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | fadh | 84 | 98.8% | 0.987 | 2.5% | 0.0% | 1.000 |
| 2 | jason | 83 | 90.4% | 0.889 | 17.9% | 2.3% | 0.977 |
| 3 | ken | 42 | 95.2% | 0.947 | 10.0% | 0.0% | 0.998 |
| 4 | marco | 84 | 95.2% | 0.949 | 7.5% | 2.3% | 0.986 |
| 5 | nasa | 84 | 86.9% | 0.853 | 20.0% | 6.8% | 0.955 |

## 3. Threshold Sensitivity Sweep (Baseline)

| Threshold | Precision | Recall | F1 | FRR | FAR |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% |
| 0.40 | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% |
| 0.50 | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% |
| 0.60 | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% |
| 0.70 | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% |
| 0.80 | 100.0% | 100.0% | 1.000 | 0.0% | 0.0% |

## 4. Error Analysis (Baseline Misclassifications)

Zero misclassifications on the baseline clean evaluation set.
