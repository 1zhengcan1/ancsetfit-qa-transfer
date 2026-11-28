"""Local, auditable dataset adapters and split construction."""
from pathlib import Path
import hashlib,json,re,os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT=Path(os.environ.get('COURSE_PROJECT_ROOT',Path(__file__).resolve().parent)).resolve()
LABELS={'qevasion':['Clear Reply','Ambivalent Reply','Clear Non-Reply'],
        'qnli':['entailment','not_entailment'],
        'emotion':['sadness','joy','love','anger','fear','surprise']}

def normalize(x):
    return re.sub(r'\s+',' ',str(x)).strip().lower()

def read_split(folder,split):
    files=[p for p in folder.rglob('*') if p.is_file() and p.suffix in ['.parquet','.jsonl','.csv'] and split in p.name]
    if not files:
        raise FileNotFoundError((folder,split))
    pieces=[]
    for p in files:
        if p.suffix=='.parquet': pieces.append(pd.read_parquet(p))
        elif p.suffix=='.jsonl': pieces.append(pd.read_json(p,lines=True))
        else: pieces.append(pd.read_csv(p))
    return pd.concat(pieces,ignore_index=True)

def adapt(df,task,split):
    df=df.copy()
    if task=='qevasion':
        df['text_a']=df['question'];df['text_b']=df['interview_answer']
        # The released dataset calls the middle class "Ambivalent";
        # the course template uses "Ambivalent Reply". Preserve raw labels.
        label_map={v:i for i,v in enumerate(LABELS[task])}
        label_map['Ambivalent']=1
        df['label']=df.clarity_label.map(label_map)
        df['group']=df['url'].fillna('').astype(str)
        missing=df.group.str.len()==0
        df.loc[missing,'group']=df.loc[missing,'title'].astype(str)+'|'+df.loc[missing,'date'].astype(str)
    elif task=='qnli':
        df['text_a']=df['question'];df['text_b']=df['sentence']
        df['group']=df.text_a.map(normalize)
    else:
        df['text_a']=df['text'];df['text_b']=''
        df['group']=df.text_a.map(normalize)
    df['id']=[f'{task}_{split}_{i}' for i in range(len(df))]
    df['source_split']=split
    df['pair_key']=(df.text_a.fillna('').map(normalize)+'||'+df.text_b.fillna('').map(normalize)).map(lambda s:hashlib.sha256(s.encode()).hexdigest())
    df['question_words']=df.text_a.fillna('').astype(str).str.split().str.len()
    df['answer_words']=df.text_b.fillna('').astype(str).str.split().str.len()
    return df

def clean(df):
    valid=df.text_a.notna() & df.label.notna() & (df.text_a.fillna('').str.strip().str.len()>0)
    if not df.id.iloc[0].startswith('emotion'):
        valid &= df.text_b.notna() & (df.text_b.fillna('').str.strip().str.len()>0)
    bad=df[~valid].copy()
    out=df[valid].copy()
    conflicts=out.groupby('pair_key').label.nunique()
    conflict_keys=set(conflicts[conflicts>1].index)
    conflicting=out[out.pair_key.isin(conflict_keys)]
    out=out[~out.pair_key.isin(conflict_keys)]
    dup=out[out.duplicated('pair_key',keep='first')]
    out=out.drop_duplicates('pair_key').copy()
    out['label']=out.label.astype(int)
    return out,{'invalid':len(bad),'conflicting_rows':len(conflicting),'duplicates':len(dup)},pd.concat([bad,conflicting,dup])

def save_df(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_parquet(path,index=False)

def main():
    audits={}
    for task,folder,testsplit,nfold in [('qevasion','qevasion','test',5),('qnli','glue/qnli','validation',10),('emotion','emotion','test',5)]:
        dest=ROOT/'data'/'processed'/task
        dest.mkdir(parents=True,exist_ok=True)
        train0=adapt(read_split(ROOT/'data'/'raw'/folder,'train'),task,'train')
        test0=adapt(read_split(ROOT/'data'/'raw'/folder,testsplit),task,testsplit)
        train,audit_tr,excluded=clean(train0)
        # Preserve the evaluation set; fail explicitly on unusable labels/text.
        assert test0.label.notna().all() and test0.text_a.notna().all()
        test=test0.copy();test['label']=test.label.astype(int)
        leak=train.group.isin(set(test.group)) | train.pair_key.isin(set(test.pair_key))
        excluded=pd.concat([excluded,train[leak]])
        overlap_rows=int(leak.sum());train=train[~leak].reset_index(drop=True)
        splitter=StratifiedGroupKFold(n_splits=nfold,shuffle=True,random_state=42)
        ti,vi=next(splitter.split(train,train.label,train.group))
        splits={'train':train.iloc[ti].copy(),'valid':train.iloc[vi].copy(),'test':test}
        for name,df in splits.items():
            df['split']=name
            save_df(df,dest/f'{name}.parquet')
            df[['id','group','label','pair_key']].to_csv(dest/f'{name}_ids.csv',index=False,encoding='utf-8-sig')
        for a,b in [('train','valid'),('train','test'),('valid','test')]:
            assert not set(splits[a].group)&set(splits[b].group),(task,a,b,'group leakage')
            assert not set(splits[a].pair_key)&set(splits[b].pair_key),(task,a,b,'pair leakage')
        excluded.to_csv(dest/'excluded_rows.csv',index=False,encoding='utf-8-sig')
        audits[task]={'raw_train':len(train0),'raw_test':len(test0),'cleaning':audit_tr,'test_source_overlap_removed':overlap_rows,
            'test_internal_duplicate_pairs':int(test.duplicated('pair_key').sum()),
            'splits':{name:{'n':len(df),'labels':df.label.value_counts().sort_index().to_dict(),'groups':df.group.nunique(),
                            'avg_question_words':float(df.question_words.mean()),'avg_answer_words':float(df.answer_words.mean())} for name,df in splits.items()}}
        (dest/'labels.json').write_text(json.dumps(LABELS[task],indent=2),encoding='utf-8')
        print(task,json.dumps(audits[task],ensure_ascii=False),flush=True)
    (ROOT/'data'/'split_audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
