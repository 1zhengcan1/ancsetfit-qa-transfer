"""Recalculate all submitted classification metrics using Python's standard library."""
from pathlib import Path
import csv,json,math

ROOT=Path(__file__).resolve().parent

def main():
    count=0
    for path in sorted((ROOT/'results').glob('*/*/metrics.json')):
        m=json.loads(path.read_text(encoding='utf-8'))
        labels=json.loads((ROOT/'data/processed'/m['task']/'labels.json').read_text())
        nclasses=len(labels);matrix=[[0]*nclasses for _ in range(nclasses)];ids=set()
        with (path.parent/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);prob_keys=[k for k in reader.fieldnames if k.startswith('p_')]
            assert len(prob_keys)==nclasses
            for row in reader:
                assert row['id'] not in ids;ids.add(row['id'])
                g,p=int(row['gold']),int(row['prediction']);probs=[float(row[k]) for k in prob_keys]
                assert all(math.isfinite(v) and 0<=v<=1 for v in probs)
                assert abs(sum(probs)-1)<1e-5 and max(range(nclasses),key=probs.__getitem__)==p
                matrix[g][p]+=1
        assert len(ids)==m['n'] and matrix==m['confusion_matrix'],str(path)
        f1=[]
        for i in range(nclasses):
            denominator=sum(matrix[i])+sum(row[i] for row in matrix)
            f1.append(2*matrix[i][i]/denominator if denominator else 0)
        accuracy=sum(matrix[i][i] for i in range(nclasses))/len(ids)
        assert abs(accuracy-m['accuracy'])<1e-10
        assert abs(sum(f1)/nclasses-m['macro_f1'])<1e-10
        count+=1
    assert count==68,f'Expected 68 experimental settings, found {count}'
    print(f'PASS: {count} settings; sample IDs, probabilities, predictions, confusion matrices, Accuracy and Macro-F1 verified.')

if __name__=='__main__':main()
