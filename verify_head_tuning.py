"""Independently verify every validation candidate and supplementary test result."""
from pathlib import Path
import csv,json,math
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'supplement/head_tuning'

def calculate(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig')));ids=[];cm=[[0]*3 for _ in range(3)]
    for row in rows:
        ids.append(row['id']);gold=int(row['gold']);pred=int(row['prediction'])
        probs=[float(v) for k,v in row.items() if k.startswith('p_')]
        assert len(probs)==3 and all(math.isfinite(v) and 0<=v<=1 for v in probs)
        assert abs(sum(probs)-1)<1e-6 and max(range(3),key=probs.__getitem__)==pred
        cm[gold][pred]+=1
    assert len(set(ids))==len(ids)
    precision=[];recall=[];f1=[]
    for i in range(3):
        actual=sum(cm[i]);predicted=sum(row[i] for row in cm);tp=cm[i][i]
        precision.append(tp/predicted if predicted else 0);recall.append(tp/actual if actual else 0)
        f1.append(2*tp/(predicted+actual) if predicted+actual else 0)
    return ids,{'accuracy':sum(cm[i][i] for i in range(3))/len(ids),'macro_precision':sum(precision)/3,
                'macro_recall':sum(recall)/3,'macro_f1':sum(f1)/3},cm

def main():
    candidates=json.loads((OUT/'validation_candidates.json').read_text(encoding='utf-8'))
    selection=json.loads((OUT/'selection.json').read_text(encoding='utf-8'))['selected']
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    validation_ids=[r['id'] for r in csv.DictReader((ROOT/'data/processed/qevasion/valid_ids.csv').open(encoding='utf-8-sig'))]
    test_ids=[r['id'] for r in csv.DictReader((ROOT/'data/processed/qevasion/test_ids.csv').open(encoding='utf-8-sig'))]
    assert not set(validation_ids)&set(test_ids)
    assert len(candidates)==12
    for name in ['frozen_mpnet','anc_k32_s42']:
        subset=[r for r in candidates if r['model']==name]
        assert [(r['C'],r['class_weight']) for r in subset]==[(c,w) for w in [None,'balanced'] for c in [.1,1.,10.]]
        best=max(subset,key=lambda r:r['macro_f1'])
        assert best==selection[name]
        for r in subset:
            file=OUT/'validation_predictions'/name/f"C{r['C']:g}_{r['class_weight'] or 'none'}.csv"
            ids,scores,_=calculate(file);assert ids==validation_ids
            assert all(abs(scores[k]-r[k])<1e-12 for k in scores)
    assert len(summary['results'])==4
    for r in summary['results']:
        ids,scores,cm=calculate(OUT/'results'/r['model']/r['variant']/'predictions.csv')
        assert ids==test_ids and cm==r['confusion_matrix']
        assert all(abs(scores[k]-r[k])<1e-12 for k in scores)
    verification={'validation_candidates_verified':12,'test_settings_verified':4,
                  'selection_matches_validation_argmax':True,'validation_test_ids_disjoint':True,
                  'probabilities_and_metrics_verified':True,'original_recovery':summary['recovery']}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
