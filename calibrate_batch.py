"""Measure GPU memory on real training steps before fixing the batch setting."""
import gc,time
import torch
import torch.nn.functional as F
from experiment import Encoder,seed_all,ROOT,dump

def measure(batch):
    seed_all(42);enc=Encoder();enc.model.train();enc.enable_checkpointing()
    opt=torch.optim.AdamW(enc.model.parameters(),lr=2e-5)
    scaler=torch.amp.GradScaler('cuda')
    # Full 256-token inputs exercise the maximum-length case, not a short toy case.
    tok=enc.tokenizer(['This is a sentence about an answer. '*80]*batch,max_length=256,truncation=True,padding='max_length',return_tensors='pt').to('cuda')
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            a=enc.forward_tokens(tok);b=enc.forward_tokens(tok);c=enc.forward_tokens(tok)
            loss=F.relu((1-F.cosine_similarity(a,b))-(1-F.cosine_similarity(a,c))+.25).mean()
        scaler.scale(loss).backward();scaler.step(opt);scaler.update()
    torch.cuda.synchronize()
    return {'batch':batch,'sequence_length':256,'steps':2,'elapsed_seconds':time.perf_counter()-start,'peak_allocated_gb':torch.cuda.max_memory_allocated()/1024**3,'peak_reserved_gb':torch.cuda.max_memory_reserved()/1024**3}

def main():
    records=[];chosen=2
    for batch in [2,8]:
        try:
            result=measure(batch);records.append(result)
            if result['peak_reserved_gb']<5.3:chosen=batch
            print(result,flush=True)
        except torch.cuda.OutOfMemoryError:
            records.append({'batch':batch,'status':'CUDA out of memory'})
        gc.collect();torch.cuda.empty_cache()
    dump(ROOT/'results/batch_calibration.json',records)
    dump(ROOT/'config/runtime.json',{'micro_batch':chosen,'gradient_accumulation':16//chosen,'effective_batch':16,'selection':'largest tested batch with peak reserved GPU memory under 5.3 GiB'})
    print('Selected microbatch',chosen,flush=True)

if __name__=='__main__':main()
