"""Case-specific interpretation of five actual baseline errors, with final-model comparison."""
import json
import pandas as pd
from prepare_data import ROOT,LABELS

NOTES={
154:('能否回到朝鲜这个话题？','回答“Please.”，即请继续提问。','短回答的语用功能','这里回答的是发言许可，简短的“请讲”已满足请求。把它判为明确不回答，说明模型未正确区分许可表达与拒答/澄清；不能仅用回答短来判定没有回答。'),
72:('关于重新任命美国检察官Patrick Fitzgerald。','追问“As a special prosecutor?”，即是否指特别检察官职务。','澄清请求','回答提出进一步的澄清问题，没有提供重新任命的信息。原标签为明确不回答中的澄清类型，词袋模型却判为明确回答。讨论对象重合并不等于完成了原问题。'),
240:('美联储降息半个百分点是否足以避免衰退？','先明确拒绝评论美联储决策，随后转谈税收和财政政策。','拒答的作用范围','开头“I do not comment on the decisions made by the Fed”明确回应了当前问题的作答意愿。其余经济政策内容可能干扰整体特征，使模型判为模糊回答。该解释基于原文，未证明具体词语对预测具有因果作用。'),
107:('你认为美国公司目前赚的钱还不够多吗？','长篇说明企业税率、国际竞争力和税制简化，未直接判断利润是否不足。','主题相关但信息需求未满足','回答与问题同属企业经济议题，但将利润判断转向税制竞争力。原标签为模糊回答，模型判为明确回答，说明主题相关性可能被误当成回答充分性。长回答中更多相关词并不保证问题得到解决。'),
17:('你会因伊拉克议题竞选反对Joe Lieberman吗？','回答“我不会介入康涅狄格州”。','隐式回答与标签边界','这句话可被读作间接表达不参与，但没有直接说明对候选人及伊拉克议题的立场。官方标签为模糊回答，模型判为明确回答，体现了间接表达与清晰度边界。不能仅凭这一例认定标注错误。')}

def main():
    baseline=pd.read_csv(ROOT/'results/qevasion/tfidf_1/predictions.csv').set_index('id')
    selected=json.loads((ROOT/'results/selected_source.json').read_text(encoding='utf-8'))['name']
    comparison='anc_k32_fullhead_s42'
    compare=pd.read_csv(ROOT/'results/qevasion'/comparison/'predictions.csv').set_index('id')
    original=pd.read_parquet(ROOT/'data/processed/qevasion/test.parquet').set_index('id')
    cases=[]
    for number,(q,a,kind,note) in NOTES.items():
        sample_id=f'qevasion_test_{number}';r=baseline.loc[sample_id];other=compare.loc[sample_id]
        assert r.gold!=r.prediction
        cases.append({'id':sample_id,'model':'tfidf_1','gold_label':LABELS['qevasion'][int(r.gold)],'predicted_label':LABELS['qevasion'][int(r.prediction)],'question_summary':q,'answer_summary':a,'error_type':kind,'analysis':note,'question':r.text_a,'answer':r.text_b,'evasion_label':original.loc[sample_id,'evasion_label'],'comparison_model':comparison,'comparison_prediction':LABELS['qevasion'][int(other.prediction)],'comparison_correct':bool(other.gold==other.prediction)})
    (ROOT/'results/error_cases.json').write_text(json.dumps({'selection':'Five actual TF-IDF unigram errors selected for distinct linguistic phenomena; qualitative examples, not a random sample or causal test. Summaries and interpretations are AI-assisted; original English text retained.','validation_selected_model':selected,'comparison_model':comparison,'cases':cases},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Five real errors checked and documented.')

if __name__=='__main__':main()
