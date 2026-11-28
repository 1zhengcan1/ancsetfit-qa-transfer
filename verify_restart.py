"""Reload saved pipelines in fresh processes and compare stored test probabilities."""
from pathlib import Path
import json,subprocess,sys,os
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent

def child(task,name,out):
    import joblib
    from experiment import Encoder,load_data,textify,close_encoder
    saved=pd.read_csv(ROOT/'results'/task/name/'predictions.csv').head(8)
    data=load_data(task,'test').set_index('id').loc[saved.id].reset_index()
    cp=ROOT/'models/qevasion/anc_k32_s42/encoder.pt'
    enc=Encoder(cp)
    classifier=joblib.load(ROOT/'models'/task/name/'classifier.joblib')
    actual=classifier.predict_proba(enc.encode(textify(data)))
    expected=saved[[c for c in saved.columns if c.startswith('p_')]].to_numpy()
    delta=float(np.max(abs(actual-expected)))
    assert delta<.005,(task,delta) # GPU batching can produce small mixed-precision differences.
    assert np.array_equal(actual.argmax(1),saved.prediction.to_numpy())
    Path(out).write_text(json.dumps({'task':task,'name':name,'n':len(saved),'max_probability_abs_difference':delta,'predictions_identical':True,'fresh_process_pid':os.getpid()}),encoding='utf-8')
    close_encoder(enc)

def main():
    if len(sys.argv)>1:return child(*sys.argv[1:])
    results=[]
    for task,name in [('qevasion','anc_k32_fullhead_s42'),('qnli','eff_source_anc_p100_s42')]:
        dest=ROOT/'results'/f'restart_{task}.json'
        env=os.environ.copy();env.update(PYTHONUTF8='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),task,name,str(dest)],check=True,env=env)
        results.append(json.loads(dest.read_text(encoding='utf-8')))
    subprocess.run([sys.executable,str(ROOT/'verify_project.py')],check=True)
    (ROOT/'results/restart_verification.json').write_text(json.dumps({'fresh_process_inference':results,'scope':'Fresh processes reload final source and target models; full metrics are recomputed from recorded predictions. This is not a second full retraining of all experiments.'},indent=2),encoding='utf-8')
    print('Fresh-process inference verified',results,flush=True)

if __name__=='__main__':main()
