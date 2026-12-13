import argparse
import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

p = argparse.ArgumentParser()
p.add_argument('--archive', default='data/har70.zip')
p.add_argument('--out', default='results')
args = p.parse_args()
archive, out = Path(args.archive), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
url = 'https://archive.ics.uci.edu/static/public/780/har70.zip'
if not archive.exists():
    archive.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, archive)

channels = ['back_x', 'back_y', 'back_z',
            'thigh_x', 'thigh_y', 'thigh_z']
labels = [1, 3, 4, 5, 6, 7, 8]
features, targets, subjects, audit, windows = [], [], [], [], []
with zipfile.ZipFile(archive) as z:
    for sid in range(501, 516):
        with z.open(f'har70plus/{sid}.csv') as f:
            df = pd.read_csv(f)
        t = pd.to_datetime(df.timestamp)
        x, y = df[channels].to_numpy(), df.label.to_numpy()
        dt = np.diff(t.astype('int64').to_numpy()) / 1e9
        assert not df.isna().any().any() and np.isfinite(x).all()
        assert not df.duplicated().any() and not t.duplicated().any()
        assert (dt > 0).all() and np.isin(y, labels).all()
        edges = np.r_[0, np.flatnonzero(dt > 0.04) + 1, len(df)]
        count, dropped, mixed = 0, 0, 0
        for a, b in zip(edges[:-1], edges[1:]):
            n = (b - a) // 100
            dropped += (b - a) % 100
            if n == 0:
                continue
            starts = a + np.arange(n) * 100
            ends = starts + 99
            wx = x[a:a + n * 100].reshape(n, 100, 6)
            wy = y[a:a + n * 100].reshape(n, 100)
            features.append(np.c_[wx.mean(1), wx.std(1)])
            targets.append(wy[:, -1])
            subjects.append(np.full(n, sid))
            windows.extend(zip([sid] * n, starts, ends,
                               t.iloc[starts], t.iloc[ends]))
            mixed += int(np.any(wy != wy[:, -1, None], axis=1).sum())
            count += n
        audit.append([sid, len(df), str(t.iloc[0]), str(t.iloc[-1]),
                      int((dt > 0.04).sum()), int(dropped), count, mixed])
        if sid == 513:
            example = {'subject': sid, 'start': str(t.iloc[0]),
                       'decision': str(t.iloc[99]), 'target': int(y[99]),
                       'back_x_mean': float(x[:100, 0].mean())}

X, y, sid = np.concatenate(features), np.concatenate(targets), np.concatenate(subjects)
train, valid = sid <= 512, sid >= 513
assert set(sid[train]).isdisjoint(sid[valid])
assert not np.isin(sid, [516, 517, 518]).any()
models = {
    'Majority': DummyClassifier(strategy='most_frequent'),
    'Forest': RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=5,
        class_weight='balanced_subsample', random_state=42, n_jobs=1)
}
predictions = pd.DataFrame({'subject': sid[valid], 'target': y[valid]})
metrics = []
for name, model in models.items():
    model.fit(X[train], y[train])
    pred = model.predict(X[valid])
    predictions[name] = pred
    metrics.append([name, accuracy_score(y[valid], pred),
                    f1_score(y[valid], pred, labels=labels,
                             average='macro', zero_division=0), len(pred)])
    cm = confusion_matrix(y[valid], pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / f'{name}_confusion.csv')
results = pd.DataFrame(metrics, columns=['model', 'accuracy', 'macro_f1', 'n'])
results.to_csv(out / 'metrics.csv', index=False)
predictions.to_csv(out / 'predictions.csv', index=False)
pd.DataFrame(audit, columns=['subject', 'rows', 'start', 'end', 'gaps',
             'tail_rows', 'windows', 'mixed_windows']).to_csv(out / 'audit.csv', index=False)
pd.DataFrame(windows, columns=['subject', 'start_row', 'end_row',
             'start_time', 'decision_time']).to_csv(out / 'windows.csv', index=False)
(out / 'alignment.json').write_text(json.dumps(example, indent=2))
print(results.to_string(index=False))
print('Reserved subjects 516-518 were not opened.')
