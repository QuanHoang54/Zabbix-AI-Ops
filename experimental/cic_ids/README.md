# CIC-IDS2017 Flow Classifier (Experimental, Track A)

Standalone XGBoost flow classifier on CIC-IDS2017. **Isolated from the
production Zabbix host-metric pipeline.**

## Task

Multi-class flow classification with 7 grouped labels:

| Label         | Source files / sub-labels                                |
|---------------|----------------------------------------------------------|
| Benign        | All files (Benign rows)                                  |
| DDoS          | DDoS-Friday                                              |
| PortScan      | Portscan-Friday                                          |
| Bot           | Botnet-Friday                                            |
| BruteForce    | FTP-Patator + SSH-Patator (Bruteforce-Tuesday)           |
| WebAttack     | Web Attack Brute Force + XSS + SQL Injection (Thursday)  |

(SQLi has only 21 samples — merged into WebAttack rather than dropped.)

## Pipeline

1. Load all 6 parquet files
2. Concatenate, replace ±inf with NaN, drop NaN rows
3. Drop zero-variance columns
4. Map 9 sub-labels → 6 grouped labels (above) + Benign
5. Undersample Benign to 5× the largest attack class
6. Stratified 70/15/15 train/val/test split
7. Train XGBoost (early stopping on validation, class-weighted)
8. Report: accuracy, classification report, confusion matrix, top features

## Files

- [data_loader.py](data_loader.py) — load + clean + label-group + undersample
- [train_cic.py](train_cic.py) — train + evaluate + save artifacts
- `models/` (created on first run) — saved classifier, scaler, label encoder, artifacts

## Usage

```powershell
cd d:\ZabbixAIOps\ZabbixOpsML
.venv\Scripts\python.exe -u experimental\cic_ids\train_cic.py
```

## Notes

- **Independent of `models/finetuned_v2`, `models/xgboost_v2`, and
  `src/middleware/`.** No production code is touched.
- Network flow features (78 cols) do NOT overlap with the 17 Zabbix host
  metrics. This model is a research baseline / potential future ensemble
  input, not a drop-in replacement for the v2 pipeline.
