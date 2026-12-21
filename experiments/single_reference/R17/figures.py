"""Read only verified product averages. All colors use fixed, zero-centered scales."""
import os
from pathlib import Path as P
root=P(__file__).resolve().parent.parent
os.environ['MPLCONFIGDIR']=str(root/'R17/.plotcache')
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap,Normalize
def font(b=False):
    return FontProperties(fname='C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc')
def label(fig,x,y,t,size=11,b=False,color='#152E42',**kw):
    fig.text(x,y,t,fontproperties=font(b),fontsize=size,color=color,**kw)
names={'rice':'大米','can':'罐体','chewinggum':'口香糖','macaroni1':'意面 1','fruit_jelly':'果冻','sheet_metal':'金属板','pcb3':'PCB 3','transistor':'晶体管','pcb4':'PCB 4','macaroni2':'意面 2','capsules':'胶囊','pcb2':'PCB 2','pipe_fryum':'管状炸制零食','fryum':'炸制零食','bottle':'瓶子','hazelnut':'榛子','screw':'螺丝'}
groups=['development','history','transfer']
labels=['开发 10 类','历史 3 类','新增 4 类']
teal='#00776e';red='#b3392a';slate='#526779'
def changes():
    f=plt.figure(figsize=(11.6,10.6),facecolor='white')
    label(f,.045,.945,'逐类检查整图排名与低误报定位',20,True)
    label(f,.045,.904,'每格为前一方法减去对照的百分点。每个产品使用同一批 64 张待测图，逐次更换 5 张单参考。',11,color=slate)
    cmap=LinearSegmentedColormap.from_list('pair',[red,'#f6dcd2','#f6f8fa','#c4e8e1',teal])
    norm=Normalize(-6,6,clip=True)
    for j,(n,a,b,title) in enumerate([('R14','Mean','SmallBoth','直接平均 − SmallBoth'),('R14','RankGap','RankMass','排名差 − 等量回填'),('R17','Dedup','Mass','供体去重 − 等量回填')]):
        rows=[]
        for g in groups:
            d=pd.read_csv(root/n/'analysis'/g/'classes.csv').set_index(['arm','product'])
            rows.append(d.loc[a]-d.loc[b])
        df=pd.concat(rows).loc[list(names),['re_auc','pro']]
        assert len(df)==17
        x=.245+.244*j
        ax=f.add_axes([x,.112,.216,.682])
        label(f,x+.108,.853,title,12,True,ha='center')
        for i,s in enumerate(['图像 AUROC','AUPRO']):
            label(f,x+.054+.108*i,.815,s,10,color=slate,ha='center')
        v=df.to_numpy()
        ax.imshow(v,cmap=cmap,norm=norm,aspect='auto')
        for (r,c),val in np.ndenumerate(v):
            ax.text(c,r,f'{val:+.2f}' if abs(val)>=.005 else '0.00',ha='center',va='center',fontsize=11,
                    color='white' if abs(val)>4.45 else '#102633',weight='bold' if abs(val)>=2 else 'normal')
        for r in range(16):
            ax.axhline(r+.5,color='white',lw=4 if r in [9,12] else 1)
        ax.axvline(.5,color='white',lw=1.5)
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        if j==0:
            for i,s in enumerate(names.values()):
                label(f,x-.014,.794-(i+.5)*.682/17,s,10,va='center',ha='right')
    for k,line in enumerate([0,10,13]):
        label(f,.029,.794-(line+.5)*.682/17,labels[k],10,True,teal,va='center')
    label(f,.045,.063,'绿色表示提高，红色表示下降。超过 ±6 点的单元格使用相同深色，数值保留原始幅度。',10,color=slate)
    label(f,.045,.034,'定位为原图像素加权、背景误报率 0–1% 的 AUPRO。整图采用调整热图后重新计算的融合分数。',10,color=slate)
    f.savefig(root/'R17/changes.png',dpi=145)
    plt.close(f)
def occupancy():
    f=plt.figure(figsize=(10,4.8))
    df=pd.read_csv(root/'R16/analysis/occupancy.csv').set_index(['stage','region'])
    label(f,.044,.89,'同一片区域会占据多个近邻名额',17,True)
    label(f,.045,.81,'四近邻中，至少有两个同图供体相距不超过 2 个图块的位置比例',11,color=slate)
    ax=f.add_axes([.20,.18,.695,.57])
    for k,(region,t,col) in enumerate([('normal_image','正常图',slate),('defect','真实缺陷区域',teal)]):
        y=np.array([2,1,0])+.16-.32*k
        v=np.array([df.loc[(g,region),'overlap_pct'] for g in groups])
        ax.barh(y,v,.26,color=col,label=t)
        for a,b in zip(y,v):ax.text(b+1,a,f'{b:.1f}%',va='center',color=col,weight='bold')
    ax.set_yticks([2,1,0],labels,fontproperties=font())
    ax.set_xlim(0,80);ax.tick_params(axis='both',length=0,pad=7,colors=slate)
    ax.set_xticks([0,20,40,60,80],['0','20','40','60','80%'])
    ax.set_axisbelow(True);ax.grid(axis='x',color='#ebeff2')
    for s in ax.spines.values():s.set_visible(False)
    ax.legend(loc='upper right',prop=font(),frameon=False,ncol=2,bbox_to_anchor=(1.15,1.17))
    label(f,.045,.041,'缺陷区域用真实掩码做事后统计，正常图覆盖全部位置。该比例不能直接解释为错误借用概率。',9,color=slate)
    f.savefig(root/'R16/overlap.png',dpi=135)
    plt.close(f)
if __name__=='__main__':
    occupancy()
    if (root/'R17/analysis/transfer/classes.csv').exists():changes()
