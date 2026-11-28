"""Local inference for the completed course models."""
import argparse,json
import joblib,pandas as pd
from experiment import Encoder,ROOT,LABELS,textify

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['qevasion','qnli'],default='qevasion');p.add_argument('--question',required=True);p.add_argument('--answer',required=True);a=p.parse_args()
    cp=ROOT/'models/qevasion/anc_k32_s42/encoder.pt'
    classifier_path=ROOT/('models/qevasion/anc_k32_fullhead_s42/classifier.joblib' if a.task=='qevasion' else 'models/qnli/eff_source_anc_p100_s42/classifier.joblib')
    enc=Encoder(cp);clf=joblib.load(classifier_path)
    data=pd.DataFrame([{'id':a.task+'_input','text_a':a.question,'text_b':a.answer}]);probs=clf.predict_proba(enc.encode(textify(data)))[0]
    print(json.dumps({'task':a.task,'prediction':LABELS[a.task][int(probs.argmax())],'probabilities':dict(zip(LABELS[a.task],map(float,probs)))},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
