# PHASE 15 : export every run's predictions (run inside the notebook session)
import zipfile
out = PROJECT_DIR.parent / 'all_predictions.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for d in sorted(RUNS_DIR.iterdir()):
        for f in ['predictions.csv', 'config.json', 'train_log.csv']:
            if (d / f).exists(): z.write(d / f, f'{d.name}/{f}')
print('saved', out)
