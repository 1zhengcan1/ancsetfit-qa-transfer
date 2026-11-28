"""Rerun a complete representative source-to-target pipeline in an empty output root."""
from pathlib import Path
import json,os,subprocess,sys,shutil,datetime
ROOT=Path(__file__).resolve().parent
FRESH=ROOT/'reproduction_check'

TARGET_CODE='''
import joblib
from experiment import *
seed_all(42)
cp=ROOT/'models/qevasion/anc_k32_s42/encoder.pt'
enc=Encoder(cp);train=load_data('qnli','train');test=load_data('qnli','test')
X=embedding_cache(enc,train,'fresh_source_train');Xt=embedding_cache(enc,test,'fresh_source_test')
clf=make_pipeline(StandardScaler(),lr()).fit(X,train.label)
name='eff_source_anc_p100_s42'
dest=ROOT/'models/qnli'/name;dest.mkdir(parents=True,exist_ok=True);joblib.dump(clf,dest/'classifier.joblib')
evaluate('qnli',name,test,clf.predict_proba(Xt),{'n_train':len(train),'ratio':1.0,'fresh_complete_pipeline':True})
close_encoder(enc)
'''

def main():
    FRESH.mkdir(exist_ok=True)
    # Link only immutable inputs. A new directory owns all newly trained outputs.
    for folder in ['data/raw','models/base']:
        for src in (ROOT/folder).rglob('*'):
            if not src.is_file():continue
            dst=FRESH/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():os.link(src,dst)
    (FRESH/'config').mkdir(exist_ok=True)
    shutil.copy2(ROOT/'config/runtime.json',FRESH/'config/runtime.json')
    env=os.environ.copy();env.update(COURSE_PROJECT_ROOT=str(FRESH),PYTHONUTF8='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='6')
    steps=[('prepare',[str(ROOT/'prepare_data.py')]),('classical',[str(ROOT/'classical_baselines.py')]),('source',['-c','from experiment import source_full_head; source_full_head(42)']),('target',['-c',TARGET_CODE])]
    for name,args in steps:
        marker=FRESH/f'{name}.done.json'
        if marker.exists():continue
        if name=='source':
            # No previous source model may stand in for fresh training.
            assert not (FRESH/'models/qevasion/anc_k32_s42/training.json').exists(),'Inspect interrupted fresh run before resuming.'
        print('FRESH PIPELINE',name,flush=True)
        with (FRESH/f'{name}.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        marker.write_text(json.dumps({'completed':datetime.datetime.now().isoformat()}),encoding='utf-8')
    import pandas as pd,numpy as np
    checks=[]
    for task,name in [('qevasion','tfidf_1'),('qevasion','tfidf_2'),('qnli','tfidf_1'),('qnli','tfidf_2'),('qevasion','anc_k32_fullhead_s42'),('qnli','eff_source_anc_p100_s42')]:
        a=pd.read_csv(ROOT/'results'/task/name/'predictions.csv');b=pd.read_csv(FRESH/'results'/task/name/'predictions.csv')
        assert a.id.tolist()==b.id.tolist()
        cols=[c for c in a if c.startswith('p_')];delta=float(np.max(abs(a[cols].to_numpy()-b[cols].to_numpy())))
        agreement=float((a.prediction==b.prediction).mean())
        checks.append({'task':task,'name':name,'n':len(a),'max_probability_abs_difference':delta,'prediction_agreement':agreement})
        assert delta<.01 and agreement>=.99,(task,name,delta,agreement)
    (ROOT/'results/fresh_pipeline_verification.json').write_text(json.dumps({'scope':'One full representative pipeline rerun: raw inputs, cleaning and splitting, classical source and target baselines, fresh source AncSetFit k32 seed42 training, full source head, new target full head, test predictions. The entire 3-seed experiment matrix is not retrained.','checks':checks},indent=2),encoding='utf-8')
    print('FRESH PIPELINE COMPLETE',checks,flush=True)

if __name__=='__main__':main()
