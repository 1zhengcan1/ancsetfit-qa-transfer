"""Evaluate predefined edits, audit truncation, select validation-best source model."""
from pathlib import Path
import json
import joblib,numpy as np,pandas as pd
from experiment import ROOT,BASE,Encoder,close_encoder,load_data,textify,dump
from sklearn.metrics import accuracy_score,f1_score
from transformers import AutoTokenizer

def select_source():
    candidates=[]
    for name in ['tfidf_1','tfidf_2','frozen_base_full','anc_k32_fullhead_s42']:
        p=ROOT/'results/qevasion'/name/'metrics.json'
        if p.exists():
            m=json.loads(p.read_text(encoding='utf-8'));v=m['metadata'].get('valid_macro_f1')
            if v is not None:candidates.append((float(v),name))
    assert len(candidates)==4,'All predeclared full-pool candidates must finish before selection.'
    best=max(candidates)[1]
    dump(ROOT/'results/selected_source.json',{'name':best,'criterion':'validation Macro-F1 only','candidates':candidates})
    return best

def probabilities(name,df):
    folder=ROOT/'models/qevasion'/name
    if name.startswith('tfidf'):
        artifact=joblib.load(folder/'model.joblib')
        return artifact['classifier'].predict_proba(artifact['vectorizer'].transform(textify(df)))
    cp=ROOT/'models/qevasion/anc_k32_s42/encoder.pt' if name=='anc_k32_fullhead_s42' else None
    enc=Encoder(cp);X=enc.encode(textify(df));p=joblib.load(folder/'classifier.joblib').predict_proba(X)
    close_encoder(enc);return p

def counterfactuals():
    data=json.loads((ROOT/'data/diagnostics/counterfactuals.json').read_text(encoding='utf-8'))
    cases=data['cases']; rows=[]
    for c in cases:
        for kind,key in [('original','original_question'),('paraphrase','paraphrase'),('replacement','replacement')]:
            gold=c['original_label'] if kind=='original' else c[kind+'_expected_label']
            rows.append({'id':c['source_id']+'_'+kind,'source_id':c['source_id'],'kind':kind,'text_a':c[key],'text_b':c['answer'],'gold':gold})
    df=pd.DataFrame(rows);summaries={}
    for name in ['tfidf_1','tfidf_2','frozen_base_full','anc_k32_fullhead_s42']:
        p=probabilities(name,df);out=df.copy();out['prediction']=p.argmax(1)
        for i in range(3):out[f'p_{i}']=p[:,i]
        orig=out[out.kind=='original'].reset_index(drop=True)
        para=out[out.kind=='paraphrase'].reset_index(drop=True)
        repl=out[out.kind=='replacement'].reset_index(drop=True)
        ok=repl.gold.notna(); expected_change=(repl.gold!=orig.gold)&ok
        summaries[name]={'n':len(cases),'original_accuracy':accuracy_score(orig.gold,orig.prediction),
             'paraphrase_accuracy':accuracy_score(para.gold,para.prediction),
             'paraphrase_consistency':float((orig.prediction==para.prediction).mean()),
             'paraphrase_both_correct':float(((orig.prediction==orig.gold)&(para.prediction==para.gold)).mean()),
             'replacement_scored_n':int(ok.sum()),'replacement_accuracy':accuracy_score(repl.gold[ok],repl.prediction[ok]),
             'replacement_expected_flip_n':int(expected_change.sum()),
             'replacement_flip_success':float((orig.prediction[expected_change]!=repl.prediction[expected_change]).mean()),
             'limitation':'Consistency alone is not correctness. Edited labels are AI-assisted diagnostic judgments without independent human verification; this is not a population estimate.'}
        dest=ROOT/'results/diagnostics';dest.mkdir(exist_ok=True)
        out.to_csv(dest/f'{name}_counterfactual_predictions.csv',index=False,encoding='utf-8-sig')
    dump(ROOT/'results/diagnostics/counterfactual_metrics.json',summaries)

def truncation_audit():
    tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True);records=[]
    for task in ['qevasion','qnli','emotion']:
        for split in ['train','valid','test']:
            df=load_data(task,split);qtr=atr=total=0;lengths=[]
            for row in df.itertuples():
                if task=='emotion':
                    n=len(tok.encode(row.text_a,add_special_tokens=False));tr=n+2>256
                    qtr+=tr;atr+=0
                else:
                    q=len(tok.encode('Question: '+row.text_a,add_special_tokens=False))
                    a=len(tok.encode('Answer: '+row.text_b,add_special_tokens=False));n=q+a
                    qtr+=q>80;atr+=a>256-min(q,80)-4;tr=(q>80 or a>256-min(q,80)-4)
                total+=tr;lengths.append(n)
            records.append({'task':task,'split':split,'n':len(df),'question_truncated_n':int(qtr),'answer_truncated_n':int(atr),'any_truncated_n':int(total),'any_truncated_rate':total/len(df),'raw_content_tokens_mean':float(np.mean(lengths)),'raw_content_tokens_p95':float(np.quantile(lengths,.95))})
    dump(ROOT/'results/diagnostics/truncation_audit.json',records)

def grouped_errors():
    name=select_source();df=pd.read_csv(ROOT/'results/qevasion'/name/'predictions.csv')
    original=load_data('qevasion','test')
    df=df.merge(original[['id','president','answer_words']],on='id',validate='one_to_one')
    df['length_group']=pd.cut(df.answer_words,bins=[-1,128,256,512,float('inf')],labels=['0–128','129–256','257–512','>512'])
    # The public test split has no president values. Use recorded interview URLs,
    # with top groups chosen by sample count rather than model performance.
    counts=df.groupby('group').size().rename('n').reset_index().sort_values(['n','group'],ascending=[False,True])
    mapping={str(url):f'G{i+1}' for i,url in enumerate(counts.group.head(5))}
    df['source_group']=df.group.map(mapping).fillna('其他')
    records=[]
    for field in ['source_group','length_group']:
        for value,g in df.groupby(field,observed=True):
            records.append({'model':name,'field':field,'group':str(value),'n':len(g),'accuracy':accuracy_score(g.gold,g.prediction),'macro_f1':f1_score(g.gold,g.prediction,labels=[0,1,2],average='macro',zero_division=0),'labels_present':sorted(int(x) for x in g.gold.unique()),'errors':int((g.gold!=g.prediction).sum()),'interview_urls':sorted(g.group.unique().tolist()) if field=='source_group' else None})
    dump(ROOT/'results/diagnostics/grouped_metrics.json',records)


def lexical_features():
    artifact=joblib.load(ROOT/'models/qevasion/tfidf_1/model.joblib')
    features=artifact['vectorizer'].get_feature_names_out();clf=artifact['classifier']
    records=[]
    for label,weights in zip(clf.classes_,clf.coef_):
        order=np.argsort(weights)[-10:][::-1]
        records.append({'label':int(label),'top_positive_terms':[{'term':str(features[i]),'coefficient':float(weights[i])} for i in order]})
    dump(ROOT/'results/diagnostics/lexical_features.json',{'model':'tfidf_1','scope':'Largest positive coefficients in each class linear score. Associations in this model, not causal explanations or standalone decision rules.','classes':records})

def main():
    select_source();lexical_features();counterfactuals();truncation_audit();grouped_errors()

if __name__=='__main__':main()
