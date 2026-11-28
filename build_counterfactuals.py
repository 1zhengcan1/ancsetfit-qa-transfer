"""Fixed diagnostic edits written before model evaluation; not official labels."""
from pathlib import Path
import json
import pandas as pd
from prepare_data import ROOT

PARAPHRASES={
122:'Will you actually build the 700 miles of physical fencing you have committed to?',
11:'What form will the multinational force take?',
90:'Looking back at Iraq, is there anything you wish you had done differently?',
124:'In discussing security needs with President Bush, did you work through all the details?',
76:'What should we expect next on the Iranian nuclear issue?',
117:'What brought you to that conclusion?',
60:'May I ask one more question about veterans?',
282:'Were the Russian elections discussed?',
30:'What is the new policy for intercepting North Korean ships?',
63:'Has Speaker Hastert become out of touch with members of his own party?',
18:'If the bill passes in the version approved yesterday by the Armed Services Committee, will you veto it?',
9:"Despite your attempts to restrain it, isn't Tehran gaining influence in the region?",
301:'What does this reveal about the Democratic leaders, their management of Congress, and your relationship with them?',
123:'Who will participate in the multinational force?',
104:'Does increasing support for Hizballah risk a wider war?',
143:'Do you think this has made the situation more complicated?',
269:'Did you talk about the option of taking the matter to the U.N. Security Council?',
233:'How can you secure a resolution supported by both sides?',
213:'What message would you give to the people who are drawn to it?',
272:'Do you worry that these exit-poll results could encourage voters of the opposing party?',
258:'What is your response to the apparent judicial rejection of your administration\'s treatment of terror suspects since 9/11?',
108:'How is Fidel Castro doing at present?',
29:'If Iran has not given the EU a definite response to the incentives package by next week, could the G-8 summit launch a move to take the issue to the U.N. Security Council?',
94:'Could you say anything about your concerns over its implications for the region?',
264:'What about closing Guantanamo Bay?',
188:'What makes this a good idea, or a bad one?',
32:'For what reasons would you agree with Senator McCain or Senator Obama?',
237:'How does Iraq relate to the subject under discussion?',
72:'What about reappointing U.S. Attorney Patrick Fitzgerald?',
49:'Is the prison going to be closed?'}

def main():
    df=pd.read_parquet(ROOT/'data/processed/qevasion/test.parquet')
    sample=pd.concat([g.sample(n=10,random_state=42) for _,g in df.groupby('label')])
    assert {int(x.rsplit('_',1)[1]) for x in sample.id}==set(PARAPHRASES)
    rows=[]
    for r in sample.itertuples():
        number=int(r.id.rsplit('_',1)[1])
        if number in [258,108]:
            replacement_label=None
            reason='原回答含不知道或无法评论的表达，其作用域随问题替换存在歧义；不强制指定新标签，不纳入替换标签正确率。'
        elif number in [94,237,72]:
            replacement_label=2
            reason='原回答为明确拒绝评论或要求澄清，即使问题换成无关问题，也不应机械要求分类翻转。'
        else:
            replacement_label=1
            reason='原回答保留原来的政治或访谈语境，未提供新问题所需的水沸点数值；按答非所问进行诊断性归类。'
        rows.append({'source_id':r.id,'original_question':r.text_a,'answer':r.text_b,'original_label':int(r.label),
            'paraphrase':PARAPHRASES[number],'paraphrase_expected_label':int(r.label),
            'replacement':'What is the boiling point of pure water at sea level in degrees Celsius?',
            'replacement_expected_label':replacement_label,'replacement_reason':reason,
            'paraphrase_note':'保留原问题的询问对象和语义；原问题为上下文片段时，不补入原文未明确的新事实。'})
    dest=ROOT/'data/diagnostics';dest.mkdir(parents=True,exist_ok=True)
    out={'provenance':'AI-assisted authored perturbations with case-by-case semantic review; no independent human annotation. Original labels are official QEvasion labels; edited labels are diagnostic judgments, not official gold.',
         'selection':'10 per original class, pandas sample random_state=42, before model predictions',
         'limitations':'Small balanced subset and one fixed unrelated question; contextual fragments and label boundaries remain ambiguous. Not a naturalistic political evasion benchmark.',
         'cases':rows}
    (dest/'counterfactuals.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved',len(rows),'cases; replacement labels available:',sum(r['replacement_expected_label'] is not None for r in rows))

if __name__=='__main__':main()
