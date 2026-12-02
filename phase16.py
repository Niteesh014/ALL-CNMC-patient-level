# ============================================================
# PHASE 16 : SUBJECT-IDENTITY PROBE
#   Question: does a single cell image reveal WHICH PATIENT it came from?
#   For each of 2 feature extractors (ImageNet-only, and our trained fold-2 model) we embed all
#   10,661 training cells, split every patient's cells 50/50, and train a linear classifier to
#   predict the patient ID. Done within HEM patients only and within ALL patients only, so the
#   disease label cannot help. Chance = 1 / number of patients.
# ============================================================
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

@torch.no_grad()
def embed(model, df):
    model.eval(); out = []
    for x, _ in make_loader(df, eval_tf):
        x = x.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=DEVICE == 'cuda'):
            f = model.forward_head(model.forward_features(x), pre_logits=True)
        out.append(f.float().cpu())
    return torch.cat(out).numpy()

probe_rows = []
for tag in ['ImageNet features (no leukemia training)', 'Trained ConvNeXt (fold-2 model)']:
    mdl = build_model(FULL['model'], pretrained=tag.startswith('ImageNet')).to(DEVICE).to(memory_format=torch.channels_last)
    if not tag.startswith('ImageNet'):
        mdl.load_state_dict(torch.load(RUNS_DIR / f'main_cv_{ABL_HELD}' / 'final_weights.pth', map_location=DEVICE))
    E = embed(mdl, train_df)
    for grp, lab in [('HEM patients only', 0), ('ALL patients only', 1)]:
        idx = np.where(train_df.label.values == lab)[0]
        subj = train_df.subject.values[idx]
        keep = pd.Series(subj).map(pd.Series(subj).value_counts()) >= 4          # need >=2 cells per half
        idx, subj = idx[keep.values], subj[keep.values]
        tr, te = train_test_split(np.arange(len(idx)), test_size=0.5, stratify=subj, random_state=SEED)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        clf.fit(E[idx][tr], subj[tr])
        acc = (clf.predict(E[idx][te]) == subj[te]).mean()
        k = len(np.unique(subj))
        probe_rows.append(dict(features=tag, group=grp, n_patients=k, n_cells=len(idx),
                               identity_accuracy=round(acc, 3), chance=round(1 / k, 3), times_chance=round(acc * k, 1)))
    del mdl; torch.cuda.empty_cache() if DEVICE == 'cuda' else None

probe = pd.DataFrame(probe_rows); probe.to_csv(RES_DIR / 'table11_subject_identity_probe.csv', index=False)
print('TABLE 11 — Can a single cell reveal which patient it came from? (linear probe, 50/50 cells per patient)')
print(probe.to_string(index=False))
import shutil; shutil.make_archive(str(PROJECT_DIR.parent / 'Leukemia_V3_results'), 'zip', RES_DIR)
print('📦 zip updated')
