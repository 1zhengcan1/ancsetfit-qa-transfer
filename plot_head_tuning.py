from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'supplement/head_tuning'
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':14})
summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
candidates=json.loads((OUT/'validation_candidates.json').read_text(encoding='utf-8'))
names={'frozen_mpnet':'冻结 MPNet','anc_k32_s42':'AncSetFit 表示'}
fig,axes=plt.subplots(1,2,figsize=(8,4.8),sharey=True)
for ax,name in zip(axes,names):
    for weight,color,label in [(None,'#2465a0','不加权'),('balanced','#dc8421','balanced 类别权重')]:
        rows=[r for r in candidates if r['model']==name and r['class_weight']==weight]
        x=np.arange(3);y=[r['macro_f1'] for r in rows]
        ax.plot(x,y,'o-',color=color,label=label)
        for xi,yi in zip(x,y):ax.annotate(f'{yi:.4f}',(xi,yi),xytext=(0,8 if weight is None else -17),textcoords='offset points',ha='center',fontsize=11)
    ax.set_xticks([0,1,2],['0.1','1','10']);ax.set_xlabel('正则化参数 C');ax.set_title(names[name]);ax.grid(axis='y',alpha=.2)
    ax.set_ylim(0,1);ax.legend(fontsize=10,loc='upper left')
axes[0].set_ylabel('验证集 Macro-F1（0—1）')
fig.suptitle('相同六组分类头参数的验证集比较',fontsize=16)
fig.text(.5,.01,'QEvasion：训练 2327 条，验证 474 条；编码器固定、256 tokens、seed=42。来源：validation_candidates.json。',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.94))
for suffix in ['png','svg']:fig.savefig(FIG/f'head_validation_grid.{suffix}',dpi=200)
plt.close(fig)

fig,ax=plt.subplots(figsize=(8.7,4.6))
models=list(names);x=np.arange(2);w=.28
for variant,offset,color,label in [('fixed',-w/2,'#7296bd','原固定参数 C=1，不加权'),('selected',w/2,'#238c85','按验证集选择分类头参数')]:
    values=[next(r['macro_f1'] for r in summary['results'] if r['model']==m and r['variant']==variant) for m in models]
    bars=ax.bar(x+offset,values,w,color=color,label=label)
    ax.bar_label(bars,labels=[f'{v:.4f}' for v in values],padding=4,fontsize=12,bbox={'facecolor':'white','edgecolor':'none','pad':1})
tfidf=json.loads((ROOT/'results/qevasion/tfidf_1/metrics.json').read_text())['macro_f1']
ax.axhline(tfidf,color='#c35939',linestyle='--',label=f'TF-IDF unigram 已调参基线：{tfidf:.4f}')
ax.set_xticks(x,list(names.values()));ax.set_ylim(0,1);ax.set_ylabel('测试集 Macro-F1（0—1）');ax.set_title('统一分类头调参前后的测试表现')
ax.legend(loc='upper left',fontsize=11);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.text(.5,.015,'固定测试集 308 条；六组参数仅按验证集选定；seed=42；单次编码器结果，无误差条。\n神经模型输入为 256 tokens，TF-IDF 使用完整文本。来源：summary.json、原 TF-IDF metrics.json。',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.09,1,1))
for suffix in ['png','svg']:fig.savefig(FIG/f'head_test_comparison.{suffix}',dpi=200)
plt.close(fig)
print('Saved two analysis figures:',FIG)
