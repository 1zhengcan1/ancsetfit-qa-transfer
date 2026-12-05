"""Predeclared validation-only classifier search for the course source task."""
from pathlib import Path
import argparse,csv,hashlib,json,os,sys,time
os.environ.setdefault('HF_HUB_OFFLINE','1')
from experiment import (ROOT,Encoder,train_encoder,embedding_cache,load_data,textify,
                        close_encoder,seed_all,LABELS)
import joblib,numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,classification_report
from threadpoolctl import threadpool_limits

OUT=ROOT/'supplement/head_tuning'
MODELS=['frozen_mpnet','anc_k32_s42']
PARAMETERS=[(c,w) for w in [None,'balanced'] for c in [.1,1.,10.]]

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def scores(gold,pred):
    p,r,f,_=precision_recall_fscore_support(gold,pred,labels=[0,1,2],average='macro',zero_division=0)
    return {'accuracy':float(accuracy_score(gold,pred)),'macro_precision':float(p),
            'macro_recall':float(r),'macro_f1':float(f)}

def prepare():
    expected={s:pd.read_csv(ROOT/'data/processed/qevasion'/f'{s}_ids.csv').id.tolist() for s in ['train','valid','test']}
    from prepare_data import main as prepare_main
    prepare_main()
    for s,ids in expected.items():assert pd.read_csv(ROOT/'data/processed/qevasion'/f'{s}_ids.csv').id.tolist()==ids,s
    print('Original source sample IDs reproduced exactly.',flush=True)

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='supplement/head_tuning')
    args=parser.parse_args();destination=(ROOT/args.output).resolve()
    if destination!=OUT.resolve():
        destination.mkdir(parents=True,exist_ok=True)
        if not (destination/'protocol.json').exists():(destination/'protocol.json').write_bytes((OUT/'protocol.json').read_bytes())
        OUT=destination
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    assert protocol['C']==[.1,1.,10.] and protocol['class_weight']==[None,'balanced']
    assert not (OUT/'selection.json').exists(),'Selection already exists; use the saved experiment rather than reopening search.'
    seed_all(42);prepare()
    old_training=ROOT/'models/qevasion/anc_k32_s42/training.json'
    if old_training.exists():dump(OUT/'original_encoder_training.json',json.loads(old_training.read_text(encoding='utf-8')))
    checkpoint=train_encoder('qevasion','anc',32,42)
    train,valid=load_data('qevasion','train'),load_data('qevasion','valid')
    assert len(train)==2327 and len(valid)==474
    assert not set(train.group)&set(valid.group)
    selections={};candidates=[]
    for name in MODELS:
        encoder=Encoder(checkpoint if name=='anc_k32_s42' else None)
        X=embedding_cache(encoder,train,f'head_tuning_{name}_train')
        Xv=embedding_cache(encoder,valid,f'head_tuning_{name}_valid')
        best=None
        for c,weight in PARAMETERS:
            started=time.perf_counter()
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=c,class_weight=weight,max_iter=2000,random_state=42,solver='lbfgs'))
            with threadpool_limits(limits=6):clf.fit(X,train.label)
            valid_probs=clf.predict_proba(Xv);valid_pred=valid_probs.argmax(1)
            candidate_id=f"C{c:g}_{weight or 'none'}"
            val_file=OUT/'validation_predictions'/name/f'{candidate_id}.csv';val_file.parent.mkdir(parents=True,exist_ok=True)
            val_rows=pd.DataFrame({'id':valid.id,'gold':valid.label,'prediction':valid_pred})
            for j,label in enumerate(LABELS['qevasion']):val_rows['p_'+label]=valid_probs[:,j]
            val_rows.to_csv(val_file,index=False,encoding='utf-8-sig')
            result={'model':name,'C':c,'class_weight':weight,**scores(valid.label,valid_pred),
                    'seconds':time.perf_counter()-started,'solver_iterations':[int(x) for x in clf[-1].n_iter_]}
            assert max(clf[-1].n_iter_)<2000,'A candidate did not converge within the fixed iteration limit.'
            candidates.append(result)
            print('VALIDATION',json.dumps(result),flush=True)
            if c==1 and weight is None:
                destination=OUT/'models'/name;destination.mkdir(parents=True,exist_ok=True)
                joblib.dump(clf,destination/'fixed.joblib')
            if best is None or result['macro_f1']>best['macro_f1']:
                best=result.copy();best_clf=clf
        joblib.dump(best_clf,OUT/'models'/name/'selected.joblib')
        selections[name]=best
        close_encoder(encoder)
    # Freeze both validation choices before loading/evaluating the test set.
    dump(OUT/'validation_candidates.json',candidates)
    dump(OUT/'selection.json',{'protocol_sha256':hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),
                             'criterion':'validation macro-F1 only','selected':selections})
    pd.DataFrame(candidates).to_csv(OUT/'validation_candidates.csv',index=False,encoding='utf-8-sig')
    print('BOTH VALIDATION SELECTIONS SAVED. TEST EVALUATION STARTS NOW.',flush=True)
    test=load_data('qevasion','test');assert len(test)==308
    assert not set(test.group)&(set(train.group)|set(valid.group))
    results=[];recovery=[]
    for name in MODELS:
        encoder=Encoder(checkpoint if name=='anc_k32_s42' else None)
        Xt=embedding_cache(encoder,test,f'head_tuning_{name}_test')
        original='anc_k32_fullhead_s42' if name=='anc_k32_s42' else 'frozen_base_full'
        old=pd.read_csv(ROOT/'results/qevasion'/original/'predictions.csv')
        assert old.id.tolist()==test.id.tolist()
        for variant in ['fixed','selected']:
            clf=joblib.load(OUT/'models'/name/f'{variant}.joblib')
            probs=clf.predict_proba(Xt);pred=probs.argmax(1)
            record={'model':name,'variant':variant,'n_test':len(test),**scores(test.label,pred),
                    'confusion_matrix':confusion_matrix(test.label,pred,labels=[0,1,2]).tolist(),
                    'classification_report':classification_report(test.label,pred,labels=[0,1,2],target_names=LABELS['qevasion'],output_dict=True,zero_division=0),
                    'parameters':selections[name] if variant=='selected' else {'C':1.,'class_weight':None}}
            folder=OUT/'results'/name/variant;dump(folder/'metrics.json',record)
            predictions=pd.DataFrame({'id':test.id,'gold':test.label,'prediction':pred})
            for i,label in enumerate(LABELS['qevasion']):predictions['p_'+label]=probs[:,i]
            predictions.to_csv(folder/'predictions.csv',index=False,encoding='utf-8-sig')
            results.append(record)
            if variant=='fixed':
                delta=float(np.max(np.abs(old[['p_'+label for label in LABELS['qevasion']]].to_numpy()-probs)))
                agreement=float((old.prediction.to_numpy()==pred).mean())
                recovery.append({'model':name,'original_result':original,'max_probability_difference':delta,'prediction_agreement':agreement})
            print('TEST',name,variant,record['macro_f1'],flush=True)
        close_encoder(encoder)
    dump(OUT/'recovery_verification.json',recovery)
    assert all(r['max_probability_difference']<.01 and r['prediction_agreement']>=.99 for r in recovery),recovery
    dump(OUT/'summary.json',{'results':results,'recovery':recovery,'test_used_for_selection':False})
    print('HEAD TUNING COMPLETE',flush=True)

if __name__=='__main__':main()
