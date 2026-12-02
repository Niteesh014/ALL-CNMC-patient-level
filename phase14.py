# ============================================================
# PHASE 14 : REVISION EXPERIMENTS  (fixes reviewer points 1, 2 and 6)
#   (a) Fold-2 VALIDATION AUROC of every variant  -> the recipe is chosen without test data
#   (b) Two extra seeds for every ablation variant -> mean ± std over 3 seeds
#   (c) Retrain the 3-fold main model with the recipe chosen in (b) and compare with the original
# ============================================================
from sklearn.metrics import roc_auc_score
import shutil

# (a) validation AUROC, seed 0 ------------------------------------------------
val = pd.DataFrame([dict(run=n, seed=s, val_AUROC=roc_auc_score(p[p.set == 'oof'].label, p[p.set == 'oof'].prob))
                    for (n, s), p in abl_preds.items()]).sort_values('val_AUROC', ascending=False)
val.to_csv(RES_DIR / 'table8_validation_auroc_seed0.csv', index=False)
print('TABLE 8 — fold-2 validation AUROC, seed 0'); print(val.round(4).to_string(index=False))

# (b) two extra seeds for every ablation variant (baselines stay single-seed) ---
for s in [1, 2]:
    for name, ch in ABLATIONS.items():
        abl_preds[(name, s)] = train_run(f'abl_{name}_s{s}', {**FULL, **ch, 'seed': SEED + s}, abl_tr, abl_eval)

rows = []
for (n, s), p in abl_preds.items():
    if n in BASELINES: continue
    o, t = p[p.set == 'oof'], p[p.set == 'test']
    for pcol, tag in [('prob', ''), ('prob_tta', ' + TTA')]:
        if tag and n != 'full': continue
        thr = thr_for_sens(o.label.values, o[pcol].values)
        m = metrics(t.label.values, t[pcol].values, thr)
        rows.append(dict(run=n + tag, val_AUROC=roc_auc_score(o.label, o[pcol]), test_AUROC=m['AUROC'],
                         Sensitivity=m['Sensitivity'], Specificity=m['Specificity'], Missed_ALL=m['Missed_ALL'],
                         False_alarms=m['False_alarms']))
ms = pd.DataFrame(rows).groupby('run', sort=False).agg(['mean', 'std'])
ms.columns = ['_'.join(c) for c in ms.columns]
ms.round(4).to_csv(RES_DIR / 'table9_ablation_3seeds.csv')
print('\nTABLE 9 — ablation over 3 seeds (mean, std)'); print(ms.round(4).to_string())

# (c) final recipe chosen on VALIDATION AUROC only, then 3-fold CV --------------
cand = ms.drop(index=[i for i in ms.index if 'TTA' in i])
best = cand['val_AUROC_mean'].idxmax()
print(f'\n>>> Recipe chosen on fold-2 VALIDATION data only: {best}')
FINAL = {**FULL, **ABLATIONS[best]}
fin = {h: train_run(f'final_{best}_cv_{h}', FINAL, train_df[train_df.fold != h],
                    {'oof': train_df[train_df.fold == h], 'test': test_df}) for h in folds}
oof2 = pd.concat([fin[h][fin[h].set == 'oof'] for h in folds], ignore_index=True)
tst2 = (pd.concat([fin[h][fin[h].set == 'test'] for h in folds])
        .groupby(['fname', 'subject', 'label'], as_index=False)[['prob', 'prob_tta']].mean())
oof2.to_csv(RES_DIR / 'oof_predictions_final.csv', index=False)
tst2.to_csv(RES_DIR / 'test_predictions_final.csv', index=False)

rows = []
for nm, (o_, t_) in {'Original recipe': (oof, tst), f'Final recipe ({best})': (oof2, tst2)}.items():
    thr = thr_for_sens(o_.label.values, o_.prob_tta.values)
    m = metrics(t_.label.values, t_.prob_tta.values, thr); ci = boot_ci(t_, 'prob_tta', thr, N_BOOT)
    po = o_.groupby('subject').agg(label=('label', 'first'), score=('prob_tta', 'mean'))
    pt = t_.groupby('subject').agg(label=('label', 'first'), score=('prob_tta', 'mean'))
    pm = metrics(pt.label.values, pt.score.values, youden_thr(po.label.values, po.score.values))
    rows.append({'model': nm, 'OOF_cell_AUROC': round(roc_auc_score(o_.label, o_.prob_tta), 3),
                 'test_cell_AUROC': f"{m['AUROC']:.3f} [{ci['AUROC'][0]:.3f}-{ci['AUROC'][1]:.3f}]",
                 'cell_Sens': round(m['Sensitivity'], 3), 'cell_Spec': round(m['Specificity'], 3),
                 'patient_AUROC': round(pm['AUROC'], 3), 'patient_Sens': round(pm['Sensitivity'], 3),
                 'patient_Spec': round(pm['Specificity'], 3),
                 'OOF_HEM_median': round(float(o_[o_.label == 0].prob_tta.median()), 3),
                 'test_HEM_median': round(float(t_[t_.label == 0].prob_tta.median()), 3)})
cmp_ = pd.DataFrame(rows); cmp_.to_csv(RES_DIR / 'table10_final_recipe.csv', index=False)
print('\nTABLE 10 — original vs final recipe (3-fold ensemble, 28 unseen subjects)'); print(cmp_.to_string(index=False))

shutil.make_archive(str(PROJECT_DIR.parent / 'Leukemia_V3_results'), 'zip', RES_DIR)
print('\n📦 Results zip updated →', PROJECT_DIR.parent / 'Leukemia_V3_results.zip')
