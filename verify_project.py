"""Behavioral checks of leakage, sampling, metrics, and saved inference."""
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,accuracy_score
from prepare_data import ROOT,LABELS

def main():
    checks=[]
    for task in LABELS:
        folder=ROOT/'data/processed'/task
        frames={s:pd.read_parquet(folder/f'{s}.parquet') for s in ['train','valid','test']}
        for a,b in [('train','valid'),('train','test'),('valid','test')]:
            assert not set(frames[a].group)&set(frames[b].group)
            assert not set(frames[a].pair_key)&set(frames[b].pair_key)
        checks.append(f'{task}: disjoint groups and text pairs')
    count=0
    for path in (ROOT/'results').glob('*/*/metrics.json'):
        m=json.loads(path.read_text(encoding='utf-8'));df=pd.read_csv(path.parent/'predictions.csv');probs=df[[f'p_{x}' for x in LABELS[m['task']]]].to_numpy()
        assert len(df)==m['n'] and df.id.is_unique
        assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5)
        assert np.array_equal(probs.argmax(1),df.prediction)
        assert abs(f1_score(df.gold,df.prediction,average='macro',labels=range(len(LABELS[m['task']])),zero_division=0)-m['macro_f1'])<1e-10
        assert abs(accuracy_score(df.gold,df.prediction)-m['accuracy'])<1e-10
        count+=1
    checks.append(f'{count} result files: metrics recalculated from predictions')
    for kind in ['base','source_anc']:
        for seed in [42,43,44]:
            paths=[ROOT/'models/qnli'/f'eff_{kind}_p{p}_s{seed}'/'train_ids.json' for p in [10,30,100]]
            if all(p.exists() for p in paths):
                sets=[set(json.loads(p.read_text())) for p in paths]
                assert sets[0]<sets[1]<sets[2]
                assert len(sets[2])==len(pd.read_parquet(ROOT/'data/processed/qnli/train.parquet'))
                checks.append(f'{kind} seed {seed}: nested 10/30/100% sets, full 100% verified')
    out={'checks':checks,'result_files_verified':count,'note':'Passing available checks does not imply all required experiments have finished.'}
    (ROOT/'results'/'verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
