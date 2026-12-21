"""Classwise changes and absolute performance on the fixed cohorts."""
import os
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
os.environ['MPLCONFIGDIR']=str(P('.plotcache').resolve())
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
def font(bold=False):
    return FontProperties(fname='C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc')
def metrics(base):
    f=pd.read_csv(base/'analysis/fusion_by_class.csv').set_index(['arm','product'])
    order=(base/'COHORT.txt').read_text().split()
    s=f.loc['SmallBoth'].loc[order]
    g=f.loc['Guard'].loc[order]
    x=f.loc['Free'].loc[order]
    return pd.DataFrame(dict(auc=s.top,pro=s.pro,worst=s.worst,
        image=s.top-g.top,location=s.pro-g.pro,robust=s.worst-g.worst,readout=s.top-x.top))
dev=metrics(P('.'))
confirm=P('confirm/analysis/fusion_by_class.csv').exists()
v=metrics(P('confirm')) if confirm else dev.iloc[:0]
colors=['#08766E','#C34330','#8592A0']
dark='#132D44'
def chart():
    data=pd.concat([dev,v])
    data.to_csv('analysis/class_comparison.csv',float_format='%.6f')
    rows=[]
    for label,frame in [('开发集',dev),('新类别验证',v)]:
        if len(frame):
            rows.append((label,None))
            for k,r in frame.iterrows():rows.append((k,r))
            rows.append((label+'均值',frame.mean()))
    H=len(rows)
    fig=plt.figure(figsize=(12,.39*H+2.45),facecolor='white')
    ax=fig.add_axes([.03,.06,.94,.87])
    ax.set_xlim(0,100);ax.set_ylim(H+1,-3.4);ax.axis('off')
    def label(x,y,s,size=10,c=dark,b=False,a='left'):
        ax.text(x,y,s,ha=a,va='center',fontsize=size,fontproperties=font(b),color=c)
    label(0,-2.86,'双层证据融合后，哪些产品的识别和定位同时改善？',18,b=True)
    label(0,-1.95,'每类 64 张待测图，每次只用一张正常参考图，共 5 次。变化量均为相对冻结 Guard 的百分点。',10,c='#516578')
    for x,title in [(0,'产品'),(20,'图像 AUROC'),(32,'定位 AUPRO'),(45,'最差参考'),(61,'图像变化'),(76,'定位变化'),(92,'最差参考变化')]:
        label(x,-.88,title,10,b=True,a='left' if x==0 else 'center')
    for i,(k,r) in enumerate(rows):
        if r is None:
            ax.axhspan(i-.46,i+.46,color='#E8F0F6')
            label(.7,i,k,10,b=True)
            continue
        strong=k.endswith('均值')
        if strong:ax.axhspan(i-.46,i+.46,color='#F0F7F5')
        label(.7,i,k,10,b=strong)
        for x,key in [(20,'auc'),(32,'pro'),(45,'worst')]:
            label(x,i,f'{r[key]:.2f}',10,b=strong,a='center')
        for x,key in [(61,'image'),(76,'location'),(92,'robust')]:
            val=r[key];clr=colors[2 if abs(val)<.005 else int(val<0)]
            ax.plot([x-3.0,x-3.0],[i-.30,i+.30],lw=.8,c='#A5B5C3')
            m=max(float(data[['image','location','robust']].abs().max().max()),1)
            ax.barh(i,4.4*val/m,left=x-3,height=.42,color=clr)
            label(x+6.9,i,f'{val:+.2f}' if abs(val)>=.005 else '0.00',9.5,c=clr,b=strong,a='right')
    label(.4,H+.3,'SmallBoth 沿用 Free 热图。定位按背景误报率 0–1% 计算。最差参考为每类 5 次图像 AUROC 的最低值。',9,c='#516578')
    fig.savefig('analysis/分类结果.png',dpi=165)
    fig.savefig('analysis/preview.png',dpi=78)
    plt.close(fig)
chart()
