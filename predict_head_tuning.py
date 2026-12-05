"""Single-example source-task inference using a validation-selected head."""
import argparse,json
import joblib,pandas as pd
from experiment import ROOT,Encoder,textify,LABELS,close_encoder

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['frozen_mpnet','anc_k32_s42'],default='anc_k32_s42')
    p.add_argument('--results-dir',default='supplement/head_tuning',help='Directory containing models/<model>/selected.joblib')
    p.add_argument('--question',required=True);p.add_argument('--answer',required=True);a=p.parse_args()
    checkpoint=ROOT/'models/qevasion/anc_k32_s42/encoder.pt' if a.model=='anc_k32_s42' else None
    encoder=Encoder(checkpoint)
    classifier=joblib.load(ROOT/a.results_dir/'models'/a.model/'selected.joblib')
    df=pd.DataFrame([{'id':'qevasion_input','text_a':a.question,'text_b':a.answer}])
    probabilities=classifier.predict_proba(encoder.encode(textify(df)))[0]
    print(json.dumps({'model':a.model,'prediction':LABELS['qevasion'][int(probabilities.argmax())],
                      'probabilities':dict(zip(LABELS['qevasion'],map(float,probabilities)))},ensure_ascii=False,indent=2))
    close_encoder(encoder)

if __name__=='__main__':main()
