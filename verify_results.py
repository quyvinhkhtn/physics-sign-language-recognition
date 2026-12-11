"""Verify the deposited synthetic pilot CSVs; not a validation of authentic signing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

root = Path(__file__).resolve().parent
x = pd.read_csv(root / 'synthetic_sequences.csv')
p = pd.read_csv(root / 'primary_predictions.csv')
r = pd.read_csv(root / 'primary_results.csv')
a = pd.read_csv(root / 'all_runs.csv')
assert len(x) == 2160 and x.sample_id.is_unique
assert x.shape[1] == 124
train = x[x.split == 'train']
test = x[x.split == 'test']
assert len(train) == 1440 and len(test) == 720
assert set(train.synthetic_identity) == set(range(10))
assert set(test.synthetic_identity) == set(range(10, 15))
assert (test.groupby('artificial_class').size() == 60).all()
assert len(r) == 17 and len(a) == 170 and len(p) == 17*720
assert set(a.stress_seed) == set(range(20261016, 20261026))
for row in r.itertuples(index=False):
    q = p[p.condition == row.condition].merge(test[['sample_id','artificial_class']], on='sample_id', validate='one_to_one')
    assert len(q) == 720 and (q.true_class == q.artificial_class).all()
    ncorrect = int((q.true_class == q.predicted_class).sum())
    pr, re, f1, _ = precision_recall_fscore_support(q.true_class, q.predicted_class, labels=np.arange(1,13), average='macro', zero_division=0)
    assert ncorrect == row.correct
    assert np.allclose([ncorrect/720, pr, re, f1], [row.accuracy, row.macro_precision, row.macro_recall, row.macro_f1], atol=1e-12, rtol=0)
    if row.condition == 'A: baseline':
        cm = pd.read_csv(root/'baseline_confusion.csv',index_col=0).to_numpy()
        assert np.array_equal(cm, confusion_matrix(q.true_class,q.predicted_class,labels=np.arange(1,13)))
print('PASS: split integrity, all 17 primary metrics, baseline confusion matrix, and run counts.')
