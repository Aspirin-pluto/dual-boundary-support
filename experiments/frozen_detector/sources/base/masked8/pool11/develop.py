from calibrate import *
def geom(d,ref):
    b,u,k,kk,peak,m,q,s,mean,maxc,_,micro,fine,coarse,slope,num=d['vals'].T
    N,v,pk,co,av,R,rhi,J,jhi,saving,p,e,y,x=d['regions'].T
    ix=np.repeat(np.arange(len(num)),num.astype(int))
    ptr=np.r_[0,np.cumsum(num.astype(int))[:-1]]
    w=N/2007
    avg=lambda a:np.add.reduceat(w*a,ptr)
    total=lambda a:np.add.reduceat(a,ptr)
    mx=lambda a:np.maximum.reduceat(a,ptr)
    st=common(ref)['middle']
    base=b-st*m
    out=dict(old=b,offset=base)
    # A region's independent contextual excess competes with concentration of anomaly energy.
    excess=v-u[ix];height=pk-u[ix]
    broad=e/(1+e)
    detail=p/(1+p)
    agree=np.sqrt(broad*detail)
    trust=1-(1-broad)*(1-detail)
    ctx=d['ctx'][:,1:-1,1:-1]/float(d['scale'])
    background=(ctx/(1+ctx)).mean((1,2))
    raw=d['raw']
    avg_detail=(raw/(1+raw)).mean((1,2))
    for name,c,ctrl in [('detail',detail,avg_detail),('broad',broad,background),('agreement',agree,np.sqrt(avg_detail*background)),('either',trust,1-(1-background)*(1-avg_detail))]:
        out[name+'_con']=base+avg(c*excess)
        out[name+'_near']=base+avg(c*(v-b[ix]))
        out[name+'_abn']=base+(avg(c)-ctrl)*s
        out[name+'_rise']=base+mx(c*excess*np.sqrt(w))
        out[name+'_mass']=base+avg(c*R)
        out[name+'_max']=base+mx(c*R*np.sqrt(w))
        out[name+'_add']=base+avg(c)*s
    return out
def dev(fn,grp='first'):
    tabs=[]
    for (c,t),d,u in episodes11(grp):
        scores=fn(d,selfref(c)[t])
        stats,_=score_episode(scores,u)
        tabs.append(stats.assign(category=c,ref=t))
    return reduce_stats(pd.concat(tabs))
if __name__=='__main__':
 a,g=dev(geom)
 print(a.round(3).sort_values('located',ascending=False).to_string())
 print(g.located.unstack(1).loc[['offset','detail_add','broad_add','agreement_add','either_add']].round(2).to_string())
