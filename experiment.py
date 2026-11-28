"""Reproduce AncSetFit and evaluate its adaptation using local models only.

The anchor triplet objective and SetFit pair objective follow the authors'
public implementation. No hosted inference or generated experimental data.
"""
from pathlib import Path
import argparse,contextlib,gc,hashlib,json,math,os,random,time,platform,sys
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('OMP_NUM_THREADS','6')
os.environ.setdefault('MPLBACKEND','Agg')
import joblib,numpy as np,pandas as pd,psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from transformers import AutoModel,AutoTokenizer,get_linear_schedule_with_warmup
from prepare_data import ROOT,LABELS

BASE=ROOT/'models'/'base'
MAXLEN=256
ANCHORS={
 'emotion':[f'The emotion is {x}' for x in LABELS['emotion']],
 'qevasion':[
  'The answer clearly provides the information requested by the question.',
  'The answer gives an ambiguous, indirect, or incomplete response to the question.',
  'The answer explicitly declines to answer, states lack of knowledge, or asks for clarification.'],
 'qnli':['The sentence contains the answer to the question.','The sentence does not contain the answer to the question.']}

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark=False

def load_data(task,split):return pd.read_parquet(ROOT/'data'/'processed'/task/f'{split}.parquet')

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)),encoding='utf-8')

def textify(df):
    if df.id.iloc[0].startswith('emotion'):return df.text_a.astype(str).tolist()
    return ('Question: '+df.text_a.astype(str)+'\nAnswer: '+df.text_b.astype(str)).tolist()

def sample_k(df,k,seed):
    return pd.concat([g.sample(n=min(k,len(g)),random_state=seed) for _,g in df.groupby('label')]).sample(frac=1,random_state=seed).reset_index(drop=True)

def lr():return LogisticRegression(C=1,max_iter=2000,random_state=42,solver='lbfgs')

def evaluate(task,name,df,probs,metadata=None):
    path=ROOT/'results'/task/name
    probs=np.asarray(probs)
    assert probs.shape==(len(df),len(LABELS[task]))
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-4)
    pred=probs.argmax(1);gold=df.label.to_numpy(); classes=list(range(len(LABELS[task])))
    p,r,f,_=precision_recall_fscore_support(gold,pred,labels=classes,average='macro',zero_division=0)
    metrics={'task':task,'name':name,'n':len(df),'accuracy':float(accuracy_score(gold,pred)),
       'macro_precision':float(p),'macro_recall':float(r),'macro_f1':float(f),
       'confusion_matrix':confusion_matrix(gold,pred,labels=classes).tolist(),
       'classification_report':classification_report(gold,pred,labels=classes,target_names=LABELS[task],output_dict=True,zero_division=0),
       'metadata':metadata or {}}
    dump(path/'metrics.json',metrics)
    output=df[['id','label','text_a','text_b','group']].copy().rename(columns={'label':'gold'})
    output['prediction']=pred
    for i,label in enumerate(LABELS[task]):output[f'p_{label}']=probs[:,i]
    output.to_csv(path/'predictions.csv',index=False,encoding='utf-8-sig')
    print(f'RESULT {task}/{name}: acc={metrics["accuracy"]:.4f} macro_f1={f:.4f}',flush=True)
    return metrics

class Encoder:
    def __init__(self,checkpoint=None,device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
        self.model=AutoModel.from_pretrained(str(BASE),local_files_only=True,attn_implementation='eager')
        if checkpoint:self.model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        self.model.to(self.device)

    def enable_checkpointing(self):
        # Transformers 4.51 MPNet has no built-in checkpointing switch.
        # Wrap each existing layer's forward without changing weights/state keys.
        for layer in self.model.encoder.layer:
            if getattr(layer,'_course_checkpointed',False):continue
            def wrap(module,original):
                def forward(*args,**kwargs):
                    if module.training and torch.is_grad_enabled():
                        return activation_checkpoint(original,*args,use_reentrant=False,**kwargs)
                    return original(*args,**kwargs)
                return forward
            layer.forward=wrap(layer,layer.forward)
            layer._course_checkpointed=True

    def tokens(self,texts):
        # Preserve a bounded question and the beginning AND ending of a long answer.
        # This is a disclosed course-task adaptation, not an original-paper setting.
        ids=[]
        for txt in texts:
            if txt.startswith('Question: ') and '\nAnswer: ' in txt:
                q,a=txt.split('\nAnswer: ',1)
                qi=self.tokenizer.encode(q,add_special_tokens=False,verbose=False)[:80]
                ai=self.tokenizer.encode('Answer: '+a,add_special_tokens=False,verbose=False)
                remaining=MAXLEN-len(qi)-4
                if len(ai)>remaining:
                    first=(remaining+1)//2;ai=ai[:first]+ai[-(remaining-first):]
                encoded=self.tokenizer.prepare_for_model(qi,ai,add_special_tokens=True,truncation=True,max_length=MAXLEN,return_token_type_ids=False)
                ids.append(encoded)
            else:
                ids.append(self.tokenizer(txt,truncation=True,max_length=MAXLEN,return_token_type_ids=False))
        assert all(len(x['input_ids'])<=MAXLEN for x in ids)
        return self.tokenizer.pad(ids,padding=True,return_tensors='pt').to(self.device)

    def forward_tokens(self,tokens):
        output=self.model(**tokens).last_hidden_state
        mask=tokens['attention_mask'].unsqueeze(-1).to(output.dtype)
        return (output*mask).sum(1)/mask.sum(1).clamp(min=1e-9)

    def encode(self,texts,batch=16):
        self.model.eval();out=[]
        with torch.inference_mode():
            i=0
            while i<len(texts):
                try:
                    tok=self.tokens(texts[i:i+batch])
                    with torch.autocast('cuda',dtype=torch.float16,enabled=self.device=='cuda'):
                        emb=self.forward_tokens(tok)
                    out.append(emb.float().cpu().numpy());i+=batch
                except torch.cuda.OutOfMemoryError:
                    if batch==1:raise
                    batch=max(1,batch//2);torch.cuda.empty_cache()
        return np.concatenate(out)

def close_encoder(enc):
    # Release caller-owned objects too; copying a finished GPU model to RAM
    # unnecessarily retains hundreds of MB on a 16 GB laptop.
    for layer in enc.model.encoder.layer:
        if getattr(layer,'_course_checkpointed',False):
            del layer.forward
            del layer._course_checkpointed
    del enc.model;del enc.tokenizer;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def embedding_cache(enc,df,key):
    signature=hashlib.sha256(('\n'.join(df.id)+'|'+str(MAXLEN)+'|headtail-v1').encode()).hexdigest()[:12]
    path=ROOT/'cache'/'embeddings'/f'{key}_{signature}.npy'
    if path.exists():return np.load(path,mmap_mode='r')
    path.parent.mkdir(parents=True,exist_ok=True)
    texts=textify(df);mem=np.lib.format.open_memmap(path.with_suffix('.partial.npy'),mode='w+',dtype='float32',shape=(len(df),768))
    for i in range(0,len(texts),1024):
        mem[i:i+1024]=enc.encode(texts[i:i+1024]);mem.flush()
        if i%10240==0:print(f'ENCODE {key}: {i}/{len(df)}',flush=True)
    del mem;path.with_suffix('.partial.npy').replace(path)
    return np.load(path,mmap_mode='r')

def train_encoder(task,method,k,seed,repeat=None):
    name=f'{method}_k{k}_s{seed}'
    out=ROOT/'models'/task/name;checkpoint=out/'encoder.pt'
    if (out/'training.json').exists() and checkpoint.exists():return checkpoint
    seed_all(seed);df=sample_k(load_data(task,'train'),k,seed)
    enc=Encoder();enc.model.train()
    enc.enable_checkpointing()
    texts=textify(df);labels=df.label.to_numpy();rng=np.random.default_rng(seed)
    repetitions=repeat or (40 if method in ['anc','letters'] else 20)
    tuples=[]
    for _ in range(repetitions):
        for i,y in enumerate(labels):
            neg=int(rng.choice(np.flatnonzero(labels!=y)))
            if method in ['anc','letters']:
                anchor=ANCHORS[task][y] if method=='anc' else f'The category is {chr(65+int(y))}.'
                tuples.append((anchor,texts[i],texts[neg]))
            else:
                pos=int(rng.choice(np.flatnonzero(labels==y)))
                tuples.extend([(texts[i],texts[pos],1.),(texts[i],texts[neg],0.)])
    rng.shuffle(tuples)
    config_path=ROOT/'config/runtime.json'
    runtime=json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {'micro_batch':2,'gradient_accumulation':8}
    micro=runtime['micro_batch'];accum=runtime['gradient_accumulation']
    assert micro*accum==16
    updates=math.ceil(len(tuples)/(micro*accum))
    optimizer=torch.optim.AdamW(enc.model.parameters(),lr=2e-5,weight_decay=.01)
    scheduler=get_linear_schedule_with_warmup(optimizer,math.ceil(updates*.1),updates)
    scaler=torch.amp.GradScaler('cuda',enabled=enc.device=='cuda',init_scale=1024.)
    optimizer_steps=0;skipped_updates=0
    optimizer.zero_grad(set_to_none=True)
    if enc.device=='cuda':torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter();history=[];running=[]
    for step,start in enumerate(range(0,len(tuples),micro)):
        chunk=tuples[start:start+micro]
        with torch.autocast('cuda',dtype=torch.float16,enabled=enc.device=='cuda'):
            a=enc.forward_tokens(enc.tokens([x[0] for x in chunk]))
            b=enc.forward_tokens(enc.tokens([x[1] for x in chunk]))
            if method in ['anc','letters']:
                c=enc.forward_tokens(enc.tokens([x[2] for x in chunk]))
                loss=F.relu((1-F.cosine_similarity(a,b))-(1-F.cosine_similarity(a,c))+.25).mean()
            else:
                target=torch.tensor([x[2] for x in chunk],device=enc.device)
                loss=F.mse_loss(F.cosine_similarity(a,b),target)
        assert torch.isfinite(loss),'nonfinite loss'
        # Normalize the final partial accumulation group by its real microbatch count.
        total_micro=math.ceil(len(tuples)/micro)
        group_start=(step//accum)*accum
        denominator=min(accum,total_micro-group_start)
        scaler.scale(loss/denominator).backward();running.append(float(loss.detach()))
        if (step+1)%accum==0 or start+micro>=len(tuples):
            scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(enc.model.parameters(),1.)
            previous_scale=scaler.get_scale()
            scaler.step(optimizer);scaler.update()
            if scaler.get_scale()>=previous_scale:
                scheduler.step();optimizer_steps+=1
            else:skipped_updates+=1
            optimizer.zero_grad(set_to_none=True)
        if step%100==0 or start+micro>=len(tuples):
            point={'microstep':step,'loss':float(np.mean(running)),'elapsed_s':time.perf_counter()-t0};history.append(point);running=[]
            print(f'TRAIN {task}/{name} {step}/{total_micro} loss={point["loss"]:.4f} elapsed={point["elapsed_s"]:.1f}s',flush=True)
    actual_optimizer_steps=int(next(s['step'].item() for s in optimizer.state.values() if 'step' in s))
    assert optimizer_steps>0 and actual_optimizer_steps==optimizer_steps==scheduler.last_epoch
    out.mkdir(parents=True,exist_ok=True)
    torch.save({n:v.detach().cpu() for n,v in enc.model.state_dict().items()},checkpoint)
    stats={'task':task,'method':method,'k_per_class':k,'seed':seed,'sample_ids':df.id.tolist(),'n_samples':len(df),'n_pairs_or_triplets':len(tuples),
       'micro_batch':micro,'gradient_accumulation':accum,'effective_batch':micro*accum,'max_length':MAXLEN,'epoch':1,'learning_rate':2e-5,
       'margin':.25,'iterations':repetitions,'elapsed_seconds':time.perf_counter()-t0,
       'implementation_version':'amp-step-aware-v2','amp_initial_scale':1024.,'optimizer_steps':optimizer_steps,'skipped_amp_updates':skipped_updates,'scheduler_steps':scheduler.last_epoch,
       'peak_cuda_allocated_gb':torch.cuda.max_memory_allocated()/1024**3 if enc.device=='cuda' else 0,
       'rss_gb':psutil.Process().memory_info().rss/1024**3,'history':history,'backbone':'sentence-transformers/paraphrase-mpnet-base-v2'}
    dump(out/'training.json',stats);close_encoder(enc)
    return checkpoint

def run_fewshot(task,method,k,seed):
    name=f'{method}_k{k}_s{seed}'
    if (ROOT/'results'/task/name/'metrics.json').exists():return
    cp=train_encoder(task,method,k,seed)
    enc=Encoder(cp);train=sample_k(load_data(task,'train'),k,seed);test=load_data(task,'test')
    X=enc.encode(textify(train));Xt=embedding_cache(enc,test,f'{task}_{name}_test')
    clf=lr().fit(X,train.label)
    joblib.dump(clf,cp.parent/'classifier.joblib')
    evaluate(task,name,test,clf.predict_proba(Xt),{'training':json.loads((cp.parent/'training.json').read_text(encoding='utf-8'))})
    close_encoder(enc)
    # Retain representative checkpoints; all runs keep configurations, hashes,
    # classifier heads, losses and predictions. Avoid filling a laptop's SSD.
    keep=(seed==42 and k==8) or (task=='qevasion' and method=='anc' and k==32 and seed==42)
    if not keep:
        with cp.open('rb') as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
        (cp.parent/'encoder_sha256.txt').write_text(digest,encoding='ascii')
        cp.unlink()

def run_baselines(task):
    seed_all(42);train=load_data(task,'train');valid=load_data(task,'valid');test=load_data(task,'test')
    if not (ROOT/'results'/task/'majority'/'metrics.json').exists():
        probs=np.zeros((len(test),len(LABELS[task])));probs[:,int(train.label.mode().iloc[0])]=1
        evaluate(task,'majority',test,probs,{'n_train':len(train)})
    for ngram in [(1,1),(1,2)]:
        name=f'tfidf_{ngram[1]}'
        if (ROOT/'results'/task/name/'metrics.json').exists():continue
        t0=time.perf_counter();best=None
        vec=TfidfVectorizer(ngram_range=ngram,max_features=30000,min_df=2,sublinear_tf=True,dtype=np.float32)
        X=vec.fit_transform(textify(train));Xv=vec.transform(textify(valid));Xt=vec.transform(textify(test))
        for weight in [None,'balanced']:
            for C in [.1,1.,10.]:
                clf=LogisticRegression(C=C,class_weight=weight,max_iter=2000,solver='liblinear' if len(LABELS[task])==2 else 'lbfgs',random_state=42)
                clf.fit(X,train.label);pred=clf.predict(Xv)
                score=precision_recall_fscore_support(valid.label,pred,average='macro',zero_division=0)[2]
                if best is None or score>best[0]:best=(score,clf,C,weight)
        out=ROOT/'models'/task/name;out.mkdir(parents=True,exist_ok=True)
        joblib.dump({'vectorizer':vec,'classifier':best[1]},out/'model.joblib')
        evaluate(task,name,test,best[1].predict_proba(Xt),{'n_train':len(train),'valid_macro_f1':best[0],'C':best[2],'class_weight':best[3],'ngram':ngram,'features':len(vec.vocabulary_),'elapsed_seconds':time.perf_counter()-t0})
    if not (ROOT/'results'/task/'frozen_base_full'/'metrics.json').exists():
        enc=Encoder();X=embedding_cache(enc,train,f'{task}_base_train');Xv=embedding_cache(enc,valid,f'{task}_base_valid');Xt=embedding_cache(enc,test,f'{task}_base_test')
        clf=make_pipeline(StandardScaler(),lr()).fit(X,train.label)
        out=ROOT/'models'/task/'frozen_base_full';out.mkdir(parents=True,exist_ok=True);joblib.dump(clf,out/'classifier.joblib')
        vf=precision_recall_fscore_support(valid.label,clf.predict(Xv),average='macro',zero_division=0)[2]
        evaluate(task,'frozen_base_full',test,clf.predict_proba(Xt),{'n_train':len(train),'encoder':'base frozen','classifier':'StandardScaler+LR C=1','valid_macro_f1':float(vf)})
        close_encoder(enc)

def source_full_head(seed=42):
    task='qevasion';name=f'anc_k32_fullhead_s{seed}'
    if (ROOT/'results'/task/name/'metrics.json').exists():return
    cp=train_encoder(task,'anc',32,seed);enc=Encoder(cp)
    train=load_data(task,'train');test=load_data(task,'test');valid=load_data(task,'valid')
    X=embedding_cache(enc,train,f'qevasion_anc32_s{seed}_train');Xt=embedding_cache(enc,test,f'qevasion_anc32_s{seed}_test')
    clf=make_pipeline(StandardScaler(),lr()).fit(X,train.label)
    dest=ROOT/'models'/task/name;dest.mkdir(parents=True,exist_ok=True);joblib.dump(clf,dest/'classifier.joblib')
    Xv=embedding_cache(enc,valid,f'qevasion_anc32_s{seed}_valid')
    vf=precision_recall_fscore_support(valid.label,clf.predict(Xv),average='macro',zero_division=0)[2]
    evaluate(task,name,test,clf.predict_proba(Xt),{'encoder_training_samples':96,'head_training_samples':len(train),'seed':seed,'encoder_checkpoint':str(cp.relative_to(ROOT)),'valid_macro_f1':float(vf)})
    close_encoder(enc)

def nested_indices(df,ratio,seed):
    rng=np.random.default_rng(seed);ids=[]
    for label in sorted(df.label.unique()):
        candidates=np.flatnonzero(df.label.to_numpy()==label);rng.shuffle(candidates)
        ids.extend(candidates[:max(1,math.floor(len(candidates)*ratio))])
    return np.array(sorted(ids))

def efficiency():
    task='qnli';train=load_data(task,'train');test=load_data(task,'test')
    # Source encoder sees QEvasion only; target labels are confined to each budget.
    cp=ROOT/'models'/'qevasion'/'anc_k32_s42'/'encoder.pt'
    assert cp.exists()
    for kind,checkpoint in [('base',None),('source_anc',cp)]:
        enc=Encoder(checkpoint);X=embedding_cache(enc,train,f'qnli_{kind}_train');Xt=embedding_cache(enc,test,f'qnli_{kind}_test')
        if kind=='source_anc':
            name='direct_source_mapping'
            if not (ROOT/'results'/task/name/'metrics.json').exists():
                clf=joblib.load(ROOT/'models'/'qevasion'/'anc_k32_fullhead_s42'/'classifier.joblib')
                p=clf.predict_proba(Xt);outp=np.column_stack([p[:,0],p[:,1]+p[:,2]])
                evaluate(task,name,test,outp,{'mapping':'P(entailment)=P(Clear Reply); other two probabilities summed','target_labels_used':0,'limitation':'Label meanings differ; diagnostic proxy only.'})
        close_encoder(enc)
        for seed in [42,43,44]:
            for ratio in [.1,.3,1.]:
                name=f'eff_{kind}_p{int(ratio*100)}_s{seed}'
                if (ROOT/'results'/task/name/'metrics.json').exists():continue
                idx=nested_indices(train,ratio,seed);t0=time.perf_counter()
                clf=make_pipeline(StandardScaler(),lr()).fit(X[idx],train.label.iloc[idx])
                meta={'seed':seed,'ratio':ratio,'n_train':len(idx),'full_pool':len(train),'frozen_encoder':kind,'elapsed_seconds':time.perf_counter()-t0,'scope':'target classifier annotation efficiency; encoder fixed and no target labels used for encoder'}
                evaluate(task,name,test,clf.predict_proba(Xt),meta)
                dest=ROOT/'models'/'qnli'/name;dest.mkdir(parents=True,exist_ok=True);joblib.dump(clf,dest/'classifier.joblib');dump(dest/'train_ids.json',train.id.iloc[idx].tolist())
    for seed in [42,43,44]:
        for ratio in [.1,.3,1.]:
            name=f'eff_tfidf_p{int(ratio*100)}_s{seed}'
            if (ROOT/'results'/task/name/'metrics.json').exists():continue
            idx=nested_indices(train,ratio,seed);part=train.iloc[idx];t0=time.perf_counter()
            vec=TfidfVectorizer(ngram_range=(1,2),max_features=30000,min_df=2,sublinear_tf=True,dtype=np.float32)
            X=vec.fit_transform(textify(part));Xt=vec.transform(textify(test));clf=LogisticRegression(C=1,max_iter=2000,solver='liblinear',random_state=42).fit(X,part.label)
            evaluate(task,name,test,clf.predict_proba(Xt),{'seed':seed,'ratio':ratio,'n_train':len(idx),'full_pool':len(train),'elapsed_seconds':time.perf_counter()-t0})

def run_smoke():
    assert torch.cuda.is_available(),'A CUDA-enabled PyTorch installation is required for the planned laptop runs.'
    seed_all(42);enc=Encoder();df=sample_k(load_data('qevasion','train'),2,42)
    enc.model.train();enc.enable_checkpointing()
    tok=enc.tokens(textify(df.iloc[:2]));out=enc.forward_tokens(tok);loss=out.square().mean();loss.backward()
    assert any(p.grad is not None and p.grad.isfinite().all() for p in enc.model.parameters())
    before=enc.encode(textify(df));path=ROOT/'models'/'smoke.pt';path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({n:v.cpu() for n,v in enc.model.state_dict().items()},path);close_encoder(enc)
    enc=Encoder(path);after=enc.encode(textify(df));delta=float(np.max(abs(before-after)));assert delta<1e-4
    stats={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'gpu_total_gb':torch.cuda.get_device_properties(0).total_memory/1024**3,'embedding_shape':list(after.shape),'save_reload_max_abs_diff':delta,'available_ram_gb':psutil.virtual_memory().available/1024**3,'total_ram_gb':psutil.virtual_memory().total/1024**3}
    dump(ROOT/'results'/'smoke.json',stats);print(stats,flush=True);close_encoder(enc)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['smoke','baselines','reproduce','source','target','efficiency','all']);args=parser.parse_args()
    stages=[args.stage] if args.stage!='all' else ['smoke','baselines','reproduce','source','target','efficiency']
    for stage in stages:
        print('STAGE',stage,flush=True)
        if stage=='smoke':run_smoke()
        if stage=='baselines':
            for task in ['qevasion','qnli']:run_baselines(task)
        if stage=='reproduce':
            for k in [2,8]:
                for seed in [42,43,44]:
                    for method in ['setfit','anc']:run_fewshot('emotion',method,k,seed)
        if stage=='source':
            for k in [8,32]:
                for seed in [42,43,44]:
                    for method in ['setfit','anc']:run_fewshot('qevasion',method,k,seed)
            run_fewshot('qevasion','letters',8,42)
            source_full_head(42)
        if stage=='target':
            for seed in [42,43,44]:
                for method in ['setfit','anc']:run_fewshot('qnli',method,8,seed)
        if stage=='efficiency':efficiency()

if __name__=='__main__':main()
