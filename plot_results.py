"""Figures are generated only from recorded samples and prediction files."""
from pathlib import Path
import json,re
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from prepare_data import ROOT,LABELS

FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':16,'figure.dpi':130,'savefig.dpi':200})
COLORS=['#2563a8','#f59e0b','#16a085','#a855f7']

def save(name,source):
    plt.tight_layout(rect=(0,.04,1,1));plt.gcf().text(.02,.008,source,fontsize=7,color='#555555')
    plt.savefig(FIG/f'{name}.png',bbox_inches='tight');plt.savefig(FIG/f'{name}.svg',bbox_inches='tight');plt.close()

def main():
    q=pd.read_parquet(ROOT/'data/processed/qevasion/train.parquet');qt=pd.read_parquet(ROOT/'data/processed/qevasion/test.parquet')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for ax,df,title in zip(axes,[q,qt],['训练集','测试集']):
        counts=df.label.value_counts().reindex(range(3),fill_value=0);ax.bar(['明确回答','模糊回答','明确不回答'],counts,color=COLORS[:3]);ax.set_title(f'QEvasion {title}（n={len(df)}）');ax.set_ylabel('样本数（条）')
        ax.set_ylim(0,counts.max()*1.25)
        for i,v in enumerate(counts):ax.text(i,v,str(v),ha='center',va='bottom')
    save('01_label_distribution','来源：data/processed/qevasion；使用本项目实际划分，无合成数据。')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    q['类别']=q.label.map(dict(enumerate(['明确回答','模糊回答','明确不回答'])))
    for ax,col,title in [(axes[0],'question_words','问题长度'),(axes[1],'answer_words','回答长度')]:
        sns.boxplot(data=q,x='类别',y=col,ax=ax,color='#9cc5df',showfliers=False);ax.set_title(title+'（按空格分词）');ax.set_xlabel('清晰度类别');ax.set_ylabel('长度（词）')
    save('02_text_lengths','来源：QEvasion 训练集；箱线图隐藏极端点，完整长度统计保存在数据文件。')
    counts=q.evasion_label.value_counts();plt.figure(figsize=(9,4));plt.barh(counts.index[::-1],counts.values[::-1],color=COLORS[0]);plt.xlabel('样本数（条）');plt.title('QEvasion 训练集细粒度策略分布')
    save('03_evasion_distribution','来源：QEvasion 训练集 evasion_label 原始字段。')
    rows=[]
    for p in (ROOT/'results').glob('*/*/metrics.json'):
        d=json.loads(p.read_text(encoding='utf-8'));rows.append({'task':d['task'],'name':d['name'],'accuracy':d['accuracy'],'macro_f1':d['macro_f1'],'n':d['n'],'metadata':d['metadata']})
    table=pd.DataFrame(rows)
    if table.empty:return
    table.drop(columns=['metadata']).to_csv(ROOT/'results'/'summary.csv',index=False,encoding='utf-8-sig')
    base_names=['majority','tfidf_1','tfidf_2','frozen_base_full','anc_k32_fullhead_s42']
    base=table[(table.task=='qevasion')&table.name.isin(base_names)].set_index('name').reindex(base_names).dropna()
    if len(base):
        plot=base[['accuracy','macro_f1']].copy();plot.index=[{'majority':'多数类','tfidf_1':'TF-IDF\n1-gram','tfidf_2':'TF-IDF\n1+2-gram','frozen_base_full':'冻结 MPNet\n+ LR','anc_k32_fullhead_s42':'Anc 表示\n+ 全量 LR'}[x] for x in plot.index]
        ax=plot.plot.bar(figsize=(10,4.6),color=COLORS[:2],rot=0);ax.set_ylim(0,1);ax.set_ylabel('得分（0—1）');ax.set_title('QEvasion 模型性能比较');ax.legend(['Accuracy','Macro-F1'])
        save('04_model_comparison','来源：results/qevasion/*/metrics.json；各模型使用相同测试集，编码器标注预算在报告中单独说明。')
    for model,filename in [('tfidf_1','05_confusion_base'),('anc_k32_fullhead_s42','06_confusion_anc')]:
        p=ROOT/'results/qevasion'/model/'metrics.json'
        if p.exists():
            d=json.loads(p.read_text(encoding='utf-8'));plt.figure(figsize=(7.5,5.2));sns.heatmap(np.array(d['confusion_matrix']),annot=True,fmt='d',cmap='Blues',vmin=0,vmax=int(qt.label.value_counts().max()),xticklabels=['明确回答','模糊回答','明确不回答'],yticklabels=['明确回答','模糊回答','明确不回答']);plt.xlabel('预测类别');plt.ylabel('真实类别');plt.title(('TF-IDF unigram' if model=='tfidf_1' else 'Anc 表示 + 全量 LR')+' 混淆矩阵')
            plt.yticks(rotation=0)
            save(filename,f'来源：QEvasion 测试集逐样本预测；n={d["n"]}；单元格单位为条。')
    for task,filename in [('emotion','07_original_reproduction'),('qevasion','08_source_fewshot')]:
        data=[]
        for row in rows:
            match=re.fullmatch(r'(anc|setfit)_k(\d+)_s(\d+)',row['name'])
            if row['task']==task and match:data.append({'method':match[1],'k':int(match[2]),'seed':int(match[3]),'score':row['accuracy'] if task=='emotion' else row['macro_f1']})
        if data:
            df=pd.DataFrame(data);plt.figure(figsize=(7,4))
            for method,col in [('setfit',COLORS[0]),('anc',COLORS[1])]:
                stats=df[df.method==method].groupby('k').score.agg(['mean','std']);plt.errorbar(stats.index,stats['mean'],yerr=stats['std'].fillna(0),marker='o',capsize=4,label={'setfit':'SetFit','anc':'AncSetFit'}[method],color=col)
            plt.xticks(sorted(df.k.unique()));plt.xlabel('每类标注训练样本数（条）');plt.ylabel('Accuracy' if task=='emotion' else 'Macro-F1');plt.ylim(0,1);plt.title(f'{"Emotion" if task=="emotion" else "QEvasion"} 少样本方法比较');plt.legend()
            save(filename,f'来源：results/{task}；误差棒为实际随机种子的样本标准差；相同 k 使用相同训练子集。')
    eff=[]
    for row in rows:
        if row['task']=='qnli' and row['name'].startswith('eff_'):
            m=re.fullmatch(r'eff_(.+)_p(\d+)_s(\d+)',row['name']);eff.append({'method':m[1],'ratio':int(m[2]),'seed':int(m[3]),'score':row['macro_f1']})
    if eff:
        df=pd.DataFrame(eff);plt.figure(figsize=(8,4.5))
        for i,(method,g) in enumerate(df.groupby('method')):
            stats=g.groupby('ratio').score.agg(['mean','std']);plt.errorbar(stats.index,stats['mean'],yerr=stats['std'].fillna(0),marker='o',capsize=4,label={'base':'通用 MPNet 表示','source_anc':'源 AncSetFit 表示','tfidf':'TF-IDF'}[method],color=COLORS[i])
        plt.xticks([10,30,100]);plt.xlabel('目标训练池标注使用比例（%）');plt.ylabel('Macro-F1');plt.ylim(0,1);plt.title('QNLI 分类器标注数据效率');plt.legend()
        save('09_data_efficiency','来源：QNLI 固定测试集；3 个嵌套分层抽样种子；编码器冻结，100% 为完整可用训练池。')
        df.to_csv(ROOT/'results'/'efficiency_runs.csv',index=False)
    target_order=['majority','tfidf_2','frozen_base_full','direct_source_mapping','eff_source_anc_p100_s42']
    target=table[(table.task=='qnli')&table.name.isin(target_order)].set_index('name').reindex(target_order).dropna().reset_index()
    if len(target):
        labels={'majority':'多数类','tfidf_2':'TF-IDF\n1+2-gram','frozen_base_full':'通用表示\n+ 目标 LR','direct_source_mapping':'源标签\n直接映射','eff_source_anc_p100_s42':'源微调表示\n+ 目标 LR'}
        plt.figure(figsize=(10,4.6));plt.bar([labels[x] for x in target.name],target.macro_f1,color=COLORS[0]);plt.ylim(0,1);plt.ylabel('Macro-F1');plt.title('QNLI 直接复用与适配后分类对比')
        save('10_transfer_comparison','来源：results/qnli；direct_source_mapping 为粗标签映射诊断，标签语义不完全等价。')
    letters=ROOT/'results/qevasion/letters_k8_s42/metrics.json'
    if letters.exists():
        names=['setfit_k8_s42','anc_k8_s42','letters_k8_s42']
        values=[json.loads((ROOT/'results/qevasion'/name/'metrics.json').read_text(encoding='utf-8'))['macro_f1'] for name in names]
        plt.figure(figsize=(7,4));plt.bar(['SetFit','语义锚点','字母锚点'],values,color=COLORS[:3]);plt.ylim(0,1);plt.ylabel('Macro-F1');plt.title('类别语义消融（每类8条，seed=42）')
        save('11_anchor_ablation','来源：QEvasion 实际预测；单次消融无误差棒，不据此推断统计显著性。')
    cf=ROOT/'results/diagnostics/counterfactual_metrics.json'
    if cf.exists():
        data=json.loads(cf.read_text(encoding='utf-8'));df=pd.DataFrame(data).T
        labels={'tfidf_1':'TF-IDF 1','tfidf_2':'TF-IDF 1+2','frozen_base_full':'冻结 MPNet','anc_k32_fullhead_s42':'Anc 表示+全量 LR'}
        df.index=[labels.get(n,n) for n in df.index]
        ax=df[['paraphrase_consistency','paraphrase_both_correct','replacement_accuracy']].astype(float).plot.bar(figsize=(9,5),rot=10,color=COLORS[:3]);ax.set_ylim(0,1.28);ax.set_yticks(np.arange(0,1.01,.2));ax.set_ylabel('比例（0—1）');ax.set_title('固定问题改写的诊断结果');ax.legend(['同义预测一致率','同义前后均正确','无关替换正确率'],loc='upper center',ncol=3,fontsize=10)
        save('12_counterfactuals','来源：预先固定30组编辑样本；替换正确率分母28；编辑标签未经独立人工复核，一致不等于正确。')
    grouped=ROOT/'results/diagnostics/grouped_metrics.json'
    if grouped.exists():
        df=pd.DataFrame(json.loads(grouped.read_text(encoding='utf-8')));fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,field,title in zip(axes,['source_group','length_group'],['按访谈来源分组','按回答词数分组']):
            g=df[df.field==field];ax.bar(g.group,g.accuracy,color=COLORS[0]);ax.set_ylim(0,1);ax.set_ylabel('Accuracy');ax.set_title(title)
            for i,(_,r) in enumerate(g.iterrows()):ax.text(i,r.accuracy+.02,f'n={r.n}',ha='center',fontsize=8)
            ax.tick_params(axis='x',rotation=15)
        save('13_group_performance','来源：选定模型的测试预测；G1–G5为样本最多的5场访谈，其余合并。人物字段缺失；分组不证明因果。')
    print('Figures updated from existing results',flush=True)

if __name__=='__main__':main()
