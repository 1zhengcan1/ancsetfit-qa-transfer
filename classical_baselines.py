"""CPU-only baseline entrypoint; usable before CUDA setup completes."""
from pathlib import Path
import json,time,joblib
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,classification_report
from prepare_data import ROOT,LABELS
from threadpoolctl import threadpool_limits

def textify(df):return ('Question: '+df.text_a.astype(str)+'\nAnswer: '+df.text_b.astype(str)).tolist()

def evaluate(task,name,df,probs,metadata):
    path=ROOT/'results'/task/name;path.mkdir(parents=True,exist_ok=True)
    pred=probs.argmax(1);gold=df.label.to_numpy();classes=list(range(len(LABELS[task])))
    p,r,f,_=precision_recall_fscore_support(gold,pred,labels=classes,average='macro',zero_division=0)
    metrics={'task':task,'name':name,'n':len(df),'accuracy':float(accuracy_score(gold,pred)),'macro_precision':float(p),'macro_recall':float(r),'macro_f1':float(f),
     'confusion_matrix':confusion_matrix(gold,pred,labels=classes).tolist(),
     'classification_report':classification_report(gold,pred,labels=classes,target_names=LABELS[task],output_dict=True,zero_division=0),'metadata':metadata}
    (path/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    out=df[['id','label','text_a','text_b','group']].rename(columns={'label':'gold'}).copy();out['prediction']=pred
    for i,label in enumerate(LABELS[task]):out[f'p_{label}']=probs[:,i]
    out.to_csv(path/'predictions.csv',index=False,encoding='utf-8-sig')
    print(f'RESULT {task}/{name}: accuracy={metrics["accuracy"]:.4f} Macro-F1={f:.4f}',flush=True)

def run(task):
    load=lambda split:pd.read_parquet(ROOT/'data'/'processed'/task/f'{split}.parquet')
    train,valid,test=[load(s) for s in ['train','valid','test']]
    p=np.zeros((len(test),len(LABELS[task])));p[:,int(train.label.mode().iloc[0])]=1
    evaluate(task,'majority',test,p,{'n_train':len(train)})
    for order in [1,2]:
        name=f'tfidf_{order}'
        if (ROOT/'results'/task/name/'metrics.json').exists():continue
        t0=time.perf_counter()
        vec=TfidfVectorizer(ngram_range=(1,order),max_features=30000,min_df=2,sublinear_tf=True,dtype=np.float32)
        X=vec.fit_transform(textify(train));Xv=vec.transform(textify(valid));Xt=vec.transform(textify(test));best=None
        for weight in [None,'balanced']:
            for C in [.1,1.,10.]:
                clf=LogisticRegression(C=C,class_weight=weight,max_iter=2000,solver='liblinear' if len(LABELS[task])==2 else 'lbfgs',random_state=42).fit(X,train.label)
                score=float(precision_recall_fscore_support(valid.label,clf.predict(Xv),average='macro',zero_division=0)[2])
                print(task,name,'C',C,'weight',weight,'valid F1',score,flush=True)
                if best is None or score>best[0]:best=(score,clf,C,weight)
        dest=ROOT/'models'/task/name;dest.mkdir(parents=True,exist_ok=True);joblib.dump({'vectorizer':vec,'classifier':best[1]},dest/'model.joblib')
        evaluate(task,name,test,best[1].predict_proba(Xt),{'n_train':len(train),'valid_macro_f1':best[0],'C':best[2],'class_weight':best[3],'ngram':[1,order],'features':len(vec.vocabulary_),'elapsed_seconds':time.perf_counter()-t0})

if __name__=='__main__':
    with threadpool_limits(limits=6):
        for task in ['qevasion','qnli']:run(task)
