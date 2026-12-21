"""Rebuild the round reports from the verified CSV files. Run after check and summarize."""
import pandas as pd,numpy as np,json,hashlib
from pathlib import Path as P
root=P(__file__).resolve().parent.parent
titles={13:'受限回填与简单平均',14:'借用前后位置排名的变化',15:'连通区域与供体选择',16:'四近邻中的重复供体',17:'让去重证据作用于完整检测器'}
intro={
13:'直接平均 Mean 在开发集上有收益，十类中只有三类同时提高整图与定位。大米一类贡献了整图提升总和的约 91%。剔除大米，平均整图提升只剩 0.10 点。Restore 的定位比同总量 Mass 高 0.10 点，历史复查又低于 SmallBoth。供体两端约束 BothEnds 比伪造供体 FakeDonor 仅高约 0.03 点。优先检验简单平均能否迁移。',
14:'Mean 在新增四类的整图与定位逐类下降。RankGap 的低误报定位均值在三组都低于同额恢复 RankMass。新增四类中，RankGap 比 SmallBoth 好，却不及冻结 Guard。原图背景在 Free 的 1% 误报阈值下，RankGap 的误报升至 1.34%。单靠增加缺陷信号无法确保低误报定位提高。详见 readout_audit.py 和 analysis/head_diagnostic.csv。',
15:'Saddle 用两点之间最强的连续高分路径限制借用，并允许另选供体。轻量开发结果同时略有上升。历史三类整图与定位都低于直接借用。新增四类定位提高，但更简单的两端限制 Ends 仍高约 0.99 点。缺少稳定支持空间连通性的独立证据。图像列和定位列都仅属于单层小模型。',
16:'Diverse 限制同图相邻供体重复入选。小模型分支在三组的低误报定位都提高，但完整整图融合均值均略降。新增四类中，只允许一张同图选票的 One 定位更高。主候选仍需与等量恢复比较。图像列是与完整 Free 融合后的分数，定位和保留列仅属于小模型。分支自身整图 AUROC 见 branch_auc。重复占位统计见 overlap.png。',
17:'Dedup 用小模型去重后撤销的折扣比例限制完整检测器的借用。Mass 是逐张图恢复相同总量的均匀对照，Shuffle 打乱位置后匹配总量。整图列来自改变后的热图、原背景扣分和原小模型分数。固定整图版本保持 SmallBoth 的整图分数，见原表 auc。'}
titles[18]='按同图供体数量匹配的机制复查'
intro[18]='Diverse 相对同数量同总量的 ByCount，三组小模型定位均值分别高 0.35、0.36 和 0.71 点，但三组按产品重抽的区间都跨过零。相对 ByCount，历史三类和新增四类的融合整图均值下降。Pair 在开发与历史组都损害定位。只根据同图供体个数决定恢复幅度缺乏支持。图像列是融合读出，定位和保留列只属于小模型。Pair 与 PairMass 同额，Diverse 与 ByCount 及 InBin 分层同额。'
def value(x):return '—' if pd.isna(x) else f'{x:.2f}'
def report(n):
    d=root/f'R{n}'
    agg=d/'analysis'
    gpu=n in (13,14,17)
    text=[f'# R{n} {titles[n]}','',intro[n],'','## 口径','',
    '每类 64 张查询图和 5 张正常参考图，每次只使用一张参考图。逐参考评估，先对每类取均值，再对类别取等权平均。最差参考为逐类五次 AUROC 最小值的均值。定位采用原图掩码与原始像素权重，AUPRO 只积分到背景误报率 1%。FPR90 是覆盖至少 90% 异常图时正常图的误报率。表中均用百分制。','',
    '保留率是在每张异常图的缺陷内部，逐点截到未借用响应后除以原始总响应，再等权平均。不同评分尺度的基线留空。该量和区域归因仅用于诊断。纠正与新增列以每 100 对异常和正常图的排名变化计，平分按半对计。参考为 '+('SmallBoth' if gpu else '轻量 Free' if n==15 else 'Pool4 与 Free 的原始整图融合')+'。','']
    if gpu:
        info=pd.read_csv(agg/'devices.csv')
        text += ['共享缓存后，每类所有方法预测和存证平均 %.2f 秒，包含重放与评估平均 %.2f 秒，PyTorch 分配峰值最大 %.1f MiB。这些是整批时间，不可推断单模型端到端吞吐率。'%(info.seal_s.mean(),info.elapsed_s.mean(),info.peak_mib.max()),'']
    else:
        cost=pd.read_csv(agg/'times.csv')
        text+=['CPU 复用特征，四个工作进程。每类全部方法生成和封存平均 %.2f 秒。未调用 GPU，不包含编码器时间。'%cost.seconds.mean(),'']
    if n<15 or n==17:
        text+=['沿用同特征适配的 [SubspaceAD](https://github.com/CLendering/SubspaceAD) 与 [AnomalyDINO](https://github.com/dammsi/AnomalyDINO)。使用同一大模型的参考增强视图。SmallBoth 与新融合方法额外使用小模型，成本和信息源不同。没有复现完整官方配置。','']
    for stage,title in [('development','十类开发'),('history','三类历史复查'),('transfer','四类迁移检查')]:
        g=agg/stage
        if not g.exists():continue
        m=pd.read_csv(g/'summary.csv',index_col=0)
        if gpu:
            h=pd.read_csv(g/'ranks.csv').groupby('arm')[['corrected','introduced']].mean()
            m=m.join(h)
            m.loc[['AnomalyDINO','SubspaceAD'],'retained']=np.nan
        text += ['## '+title,'','| 方法 | 图像 AUROC | AP | 像素 AUROC | AUPRO | 最差参考 | FPR90 ↓ | 保留 | 纠正 | 新增 ↓ |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        k='re_' if gpu else ''
        cols=[k+'auc',k+'ap','pixel','pro',k+'worst',k+'fpr90','retained','corrected','introduced']
        for a,r in m[cols].iterrows():
            text.append('| '+a+' | '+' | '.join(map(value,r))+' |')
        text+=['',f'[逐类成绩](analysis/{stage}/classes.csv) · [差值、胜负和逐类剔除检查](analysis/{stage}/effects.csv)','']
    text+=['## 接续材料','','[实验假设与对照](PLAN.md) · [逐参考原始指标](analysis/metrics.csv) · [逐图评分](analysis/images.csv.gz)','',
           '产品自助法按类成对重抽 10,000 次。只有 3 或 4 个产品时，分位区间仅表示现有产品的敏感性。误报一列越低越好，effects.csv 的 win 字段按数值增加计。样本重复使用，不作独立论文验证。']
    (d/'结果.md').write_bytes(('\n'.join(text)+'\n').encode('utf8'))
if __name__=='__main__':
    for n in range(13,19):
        if (root/f'R{n}/analysis/development/summary.csv').exists():report(n)
