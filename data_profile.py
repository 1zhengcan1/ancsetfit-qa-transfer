"""Record original schema, missingness, lengths, and source-group distributions."""
import json
import pandas as pd
from prepare_data import ROOT,read_split

def main():
    profiles={}
    for task,folder,splits in [('qevasion','qevasion',['train','test']),('qnli','glue/qnli',['train','validation']),('emotion','emotion',['train','test'])]:
        profiles[task]={}
        for split in splits:
            frame=read_split(ROOT/'data/raw'/folder,split)
            profiles[task][split]={'n':len(frame),'fields':{c:{'dtype':str(frame[c].dtype),'missing_n':int(frame[c].isna().sum()),'missing_fraction':float(frame[c].isna().mean())} for c in frame.columns}}
    for split in ['train','valid','test']:
        df=pd.read_parquet(ROOT/'data/processed/qevasion'/f'{split}.parquet')
        group=df.groupby(['group','president'],dropna=False).size().reset_index(name='n')
        group.to_csv(ROOT/'data/processed/qevasion'/f'{split}_source_group_counts.csv',index=False,encoding='utf-8-sig')
        profiles['qevasion'][f'processed_{split}']={'president_counts':df.president.value_counts(dropna=False).to_dict(),'question_words':df.question_words.describe(percentiles=[.5,.95,.99]).to_dict(),'answer_words':df.answer_words.describe(percentiles=[.5,.95,.99]).to_dict(),'largest_interview_group_n':int(group.n.max())}
        profiles['qevasion'][f'processed_{split}']['evasion_counts']=df.evasion_label.value_counts().to_dict()
        profiles['qevasion'][f'processed_{split}']['answer_words_median_by_label']=df.groupby('label').answer_words.median().to_dict()
    (ROOT/'results/data_profile.json').write_text(json.dumps(profiles,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Original schema and source-group distributions recorded.')

if __name__=='__main__':main()
