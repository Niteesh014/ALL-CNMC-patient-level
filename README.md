# ALL-CNMC-patient-level

Code and predictions for the manuscript:

**Patient-Disjoint Evaluation of Deep Learning for Acute Lymphoblastic Leukemia Detection: Training Strategies, Patient-Level Diagnosis and Score Shift on Unseen Subjects**
Niteesh Kumar, Jahanvi, Pranav Singh — Dev Bhoomi Uttarakhand University

## Contents

| File | What it is |
|---|---|
| `Leukemia_V3_Research_CNMC2019.ipynb` | Main notebook (Kaggle, T4 GPU): data loading, patient-disjoint folds, training, Tables 1–7 of the original pipeline |
| `phase14.py` | Fold-2 validation AUROC, three-seed ablation, final-recipe retraining |
| `phase15.py` | Exports all predictions to `all_predictions.zip` |
| `phase16.py` | Subject-identity linear probe (manuscript Table 7) |
| `all_predictions.zip` | Validation and test predictions of every trained model (`<run>/predictions.csv`, `config.json`, `train_log.csv`) |
| `analysis.py` | Recomputes manuscript Tables 2, 4, 5, 6, 8, 9 and Figs. 1–4 from the predictions |
| `score_shift_all_models.csv` | Per-model normal-cell scores (lists the 22 ConvNeXt models trained on folds 0–1) |
| `results/` | CSV tables exported by the notebook (`table1`–`table11`) |

## Patient splits

Subjects are parsed from the C-NMC file names. Folds follow the official training folds (`fold_0`, `fold_1`, `fold_2`); the official preliminary test set (28 subjects) is the test set. In every `predictions.csv`, the `subject` column gives the subject ID and the `set` column marks validation (`oof`) or `test` rows, so the split of every model can be checked directly.

## Reproduce the numbers

```bash
pip install pandas numpy scikit-learn matplotlib
unzip all_predictions.zip -d preds
# edit the paths P (predictions) and R3 (results/) at the top of analysis.py
python analysis.py
```

Bootstrap results use a fixed seed (0), so a rerun gives the reported numbers exactly.

## Data

C-NMC 2019 is available from The Cancer Imaging Archive: https://doi.org/10.7937/tcia.2019.dc64i46r (Kaggle mirror: `andrewmvd/leukemia-classification`). Images are not redistributed here.

## Note

Research prototype; not validated for clinical use. The score-shift and identity-probe analyses are exploratory.
