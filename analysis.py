import pandas as pd, numpy as np, glob, json, os
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P='preds'; OUT='.'; R3='results'
BLUE,ORANGE,GRAY,TXT,TXT2='#257de0','#f47230','#9a9a9a','#191919','#666666'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#bbbbbb','axes.labelcolor':TXT,'xtick.color':TXT2,'ytick.color':TXT2,'axes.grid':True,'grid.color':'#ececec','grid.linewidth':0.6})
rng=np.random.default_rng(0)
def load(r):
    d=pd.read_csv(f'{P}/{r}/predictions.csv'); c='prob_tta'
    return d[d.set!='test'].reset_index(drop=True), d[d.set=='test'].reset_index(drop=True)
def boot_auc(y,p,s,B=1000):
    subs=np.unique(s); g={u:np.where(s==u)[0] for u in subs}; a=[]
    for _ in range(B):
        ii=np.concatenate([g[u] for u in rng.choice(subs,len(subs))])
        if y[ii].min()!=y[ii].max(): a.append(roc_auc_score(y[ii],p[ii]))
    return np.percentile(a,[2.5,97.5])
def sens95(y,p):
    pos=np.sort(p[y==1]); return pos[int(np.floor(0.05*len(pos)))]
def youden(y,p):
    f,t,th=roc_curve(y,p); return th[np.argmax(t-f)]
def pat(d,c='prob_tta'): return d.groupby('subject').agg(y=('label','first'),m=(c,'mean'),n=('label','size'))
C='prob_tta'
recs=[('Original','main'),('Final (basic aug.)','final_basic_augmentation')]
# ---------- T2 cell-level per model ----------
t2=[]; t4=[]; ens={}
for lab,rec in recs:
    Ts=[]
    for f in range(3):
        v,t=load(f'{rec}_cv_fold_{f}'); Ts.append(t.set_index('fname'))
        th=sens95(v.label.values,v[C].values); y=t.label.values; p=t[C].values
        ci=boot_auc(y,p,t.subject.values)
        t2.append([lab,f'Fold-{f} model',f'{roc_auc_score(v.label,v[C]):.3f}',f'{roc_auc_score(y,p):.3f} [{ci[0]:.3f}–{ci[1]:.3f}]',
                   f'{th:.3f}',f'{(p[y==1]>=th).mean():.3f}',f'{(p[y==0]<th).mean():.3f}',str(int(((p<th)&(y==1)).sum())),str(int(((p>=th)&(y==0)).sum()))])
        Pv,Pt=pat(v),pat(t); tp=youden(Pv.y,Pv.m)
        t4.append([lab,f'Fold-{f} model',f'{roc_auc_score(Pt.y,Pt.m):.3f}',f'{tp:.3f}',
                   f'{int((Pt.m[Pt.y==1]>=tp).sum())}/13',f'{int((Pt.m[Pt.y==0]<tp).sum())}/15'])
    y=Ts[0].label.values; s=Ts[0].subject.values; p=sum(T[C] for T in Ts).values/3
    ens[rec]=pd.DataFrame({'y':y,'s':s,'p':p})
    ci=boot_auc(y,p,s)
    t2.append([lab,'3-model ensemble','–',f'{roc_auc_score(y,p):.3f} [{ci[0]:.3f}–{ci[1]:.3f}]','–','–','–','–','–'])
    Pe=ens[rec].groupby('s').agg(y=('y','first'),m=('p','mean'))
    _bs=[];_r=np.random.default_rng(0)
    for _ in range(1000):
        _q=Pe.iloc[_r.integers(0,len(Pe),len(Pe))]
        if _q.y.nunique()==2: _bs.append(roc_auc_score(_q.y,_q.m))
    _ci=np.percentile(_bs,[2.5,97.5])
    t4.append([lab,'3-model ensemble, fixed 0.5',f'{roc_auc_score(Pe.y,Pe.m):.3f} [{_ci[0]:.3f}–{_ci[1]:.3f}]','0.500',f'{int((Pe.m[Pe.y==1]>=.5).sum())}/13',f'{int((Pe.m[Pe.y==0]<.5).sum())}/15'])
json.dump({'t2':t2,'t4':t4},open(f'{OUT}/t2t4.json','w'),ensure_ascii=False,indent=0)
for r in t2: print(r)
for r in t4: print(r)
# ---------- score shift table ----------
rows=[]
for d in sorted(glob.glob(P+'/*')):
    n=os.path.basename(d); v,t=load(n)
    fold2_in_train = (n.endswith('fold_0') or n.endswith('fold_1'))
    rows.append(dict(run=n,fold2_in_training=fold2_in_train,val_HEM_med=v[C][v.label==0].median(),
      test_HEM_med=t[C][t.label==0].median(),test_ALL_med=t[C][t.label==1].median(),test_AUROC=roc_auc_score(t.label,t[C]),
      convnext=not any(k in n for k in ['resnet','efficientnet'])))
S=pd.DataFrame(rows); S.to_csv(f'{OUT}/score_shift_all_models.csv',index=False)
for k,g in S.groupby('fold2_in_training'):
    print('fold2 in training' if k else 'no fold2', len(g),'testHEMmed %.2f–%.2f'%(g.test_HEM_med.min(),g.test_HEM_med.max()),
      'valHEMmed %.3f–%.3f'%(g.val_HEM_med.min(),g.val_HEM_med.max()),'AUROC %.3f–%.3f'%(g.test_AUROC.min(),g.test_AUROC.max()))
    gc=g[g.convnext]; print('   convnext only',len(gc),'testHEMmed %.2f–%.2f'%(gc.test_HEM_med.min(),gc.test_HEM_med.max()),'AUROC %.3f–%.3f'%(gc.test_AUROC.min(),gc.test_AUROC.max()))
# ---------- conformal per model ----------
def crc_thr(cal,alpha):
    A=cal[cal.label==1]; groups=[g[C].values for _,g in A.groupby('subject')]; n=len(groups)
    cands=np.sort(np.unique(A[C].values))[::-1]
    for t in cands:
        if (sum((g<t).mean() for g in groups)+1)/(n+1)<=alpha: return t
    return -np.inf
def naive_thr(cal,alpha):
    pos=np.sort(cal[C][cal.label==1].values); k=int(np.floor(alpha*(len(pos)+1)))
    return pos[k-1] if k>=1 else -np.inf
def evalt(ev,t):
    A=ev[ev.label==1]; f=A.groupby('subject')[C].apply(lambda x:(x<t).mean())
    return f.mean(), f.max(), (ev[C][ev.label==0]<t).mean()
t6=[]
for alpha in [0.05,0.10,0.15]:
    for mname,fn in [('Cell-level (naive)',naive_thr),('Patient-level CRC',crc_thr)]:
        fr=[];sp=[];wo=[];triv=0
        for f in range(3):
            v,t=load(f'main_cv_fold_{f}'); th=fn(v,alpha); triv+=np.isinf(th)
            m,w,s=evalt(t,th); fr.append(m); wo.append(w); sp.append(s)
        t6.append([f'{alpha:.2f}',mname]+[f'{x:.3f}' for x in fr]+[f'{sum(x<=alpha for x in fr)}/3',f'{max(wo):.3f}',f'{np.mean(sp):.3f}']+([f'{triv} trivial'] if triv else ['']))
for r in t6: print(r)
# within-fold exchangeable simulation
t7=[]
for alpha in [0.05,0.10,0.15]:
    for mname,fn in [('Cell-level (naive)',naive_thr),('Patient-level CRC',crc_thr)]:
        fr=[];sp=[];tv=0;N=0
        for f in range(3):
            v,_=load(f'main_cv_fold_{f}')
            subsA=v.subject[v.label==1].unique(); subsH=v.subject[v.label==0].unique()
            for b in range(300):
                ca=set(rng.choice(subsA,int(round(.6*len(subsA))),replace=False))|set(rng.choice(subsH,max(1,int(round(.6*len(subsH)))),replace=False))
                cal=v[v.subject.isin(ca)]; ev=v[~v.subject.isin(ca)]
                if ev.label.nunique()<2: continue
                th=fn(cal,alpha); tv+=np.isinf(th); N+=1
                m,_,s=evalt(ev,th); fr.append(m); sp.append(s)
        t7.append([f'{alpha:.2f}',mname,f'{np.mean(fr):.3f}','Yes' if np.mean(fr)<=alpha else 'No',f'{np.mean(sp):.3f}',f'{100*tv/N:.0f}%'])
for r in t7: print(r)
json.dump({'t6':t6,'t7':t7},open(f'{OUT}/t6t7.json','w'),ensure_ascii=False)
# ---------- cells needed (ensemble AUROC) ----------
t5=[]; E=ens['main']
ks=[1,2,3,5,10,20,30,50]; curve={}
for lab,rec in recs:
    E=ens[rec]; g={s:d.p.values for s,d in E.groupby('s')}; yy={s:d.y.iloc[0] for s,d in E.groupby('s')}
    res=[]
    for k in ks:
        a=[]
        for b in range(500):
            m=[rng.choice(g[s],min(k,len(g[s])),replace=False).mean() for s in g]
            a.append(roc_auc_score([yy[s] for s in g],m))
        res.append((np.mean(a),np.std(a)))
    curve[lab]=res
t5=[[str(k),f'{curve["Original"][i][0]:.3f} ± {curve["Original"][i][1]:.3f}',f'{curve["Final (basic aug.)"][i][0]:.3f} ± {curve["Final (basic aug.)"][i][1]:.3f}'] for i,k in enumerate(ks)]
for r in t5: print(r)
json.dump({'t5':t5},open(f'{OUT}/t5.json','w'),ensure_ascii=False)
# ================= FIGURES =================
# Fig1 ROC per model + ensemble, original recipe
fig,ax=plt.subplots(1,2,figsize=(7.2,3.4))
cols=[BLUE,'#00b894',ORANGE]
for f in range(3):
    v,t=load(f'main_cv_fold_{f}')
    fp,tp,_=roc_curve(t.label,t[C]); ax[0].plot(fp,tp,color=cols[f],lw=1.6,label=f'Fold-{f} model ({roc_auc_score(t.label,t[C]):.3f})')
    Pt=pat(t); fp,tp,_=roc_curve(Pt.y,Pt.m); ax[1].plot(fp,tp,color=cols[f],lw=1.6,drawstyle='steps-post',label=f'Fold-{f} model ({roc_auc_score(Pt.y,Pt.m):.3f})')
E=ens['main']; fp,tp,_=roc_curve(E.y,E.p); ax[0].plot(fp,tp,color=TXT,lw=2,ls='--',label=f'Ensemble ({roc_auc_score(E.y,E.p):.3f})')
Pe=E.groupby('s').agg(y=('y','first'),m=('p','mean')); fp,tp,_=roc_curve(Pe.y,Pe.m); ax[1].plot(fp,tp,color=TXT,lw=2,ls='--',drawstyle='steps-post',label=f'Ensemble ({roc_auc_score(Pe.y,Pe.m):.3f})')
for a,tt in zip(ax,['(a) Cell level','(b) Patient level']):
    a.plot([0,1],[0,1],color='#cccccc',lw=1); a.set_xlabel('False positive rate'); a.set_ylabel('True positive rate'); a.set_title(tt,loc='left',fontsize=10,color=TXT)
    a.legend(frameon=False,fontsize=7.5,loc='lower right'); a.set_xlim(0,1); a.set_ylim(0,1.01)
plt.tight_layout(); plt.savefig(f'{OUT}/Fig1.png',dpi=300); plt.close()
# Fig2 shift
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3),gridspec_kw={'width_ratios':[1.25,1]})
bins=np.linspace(0,1,26)
for f,ls in zip(range(3),['-','-','-']):
    v,t=load(f'main_cv_fold_{f}')
for i,f in enumerate([0,2]):
    pass
v0,t0=load('main_cv_fold_0'); v2,t2_=load('main_cv_fold_2')
ax[0].hist(t0[C][t0.label==0],bins=bins,color=BLUE,alpha=.85,label='Fold-0 model (fold 2 in training)',rwidth=.9)
ax[0].hist(t2_[C][t2_.label==0],bins=bins,histtype='step',color=ORANGE,lw=2,label='Fold-2 model (fold 2 held out)')
ax[0].set_xlabel('Predicted P(ALL) for normal test cells'); ax[0].set_ylabel('Cells'); ax[0].legend(frameon=False,fontsize=7.5,loc='upper center')
ax[0].set_title('(a) Normal cells of the 28 test subjects',loc='left',fontsize=10,color=TXT)
S['grp']=np.where(S.fold2_in_training,'Fold 2 in training\n(n = %d)'%S.fold2_in_training.sum(),'Fold 2 not in training\n(n = %d)'%(~S.fold2_in_training).sum())
for j,(k,g) in enumerate(S.groupby('fold2_in_training')):
    x=np.full(len(g),1-j)+rng.uniform(-.12,.12,len(g))
    ax[1].scatter(x,g.test_HEM_med,s=34,color=BLUE if k else ORANGE,edgecolor='white',linewidth=1,zorder=3)
ax[1].set_xticks([0,1]); ax[1].set_xticklabels(['Fold 2 in training\n(%d models)'%S.fold2_in_training.sum(),'Fold 2 held out\n(%d models)'%(~S.fold2_in_training).sum()])
ax[1].set_xlim(-.5,1.5); ax[1].set_ylim(0,1); ax[1].set_ylabel('Median P(ALL), normal test cells')
ax[1].set_title('(b) Every trained model',loc='left',fontsize=10,color=TXT)
plt.tight_layout(); plt.savefig(f'{OUT}/FigShift.png',dpi=300); plt.close()
# Fig3 ablation 3 seeds
T9=pd.read_csv(f'{R3}/table9_ablation_3seeds.csv')
names={'full':'Full configuration','full + TTA':'Full + TTA','no_weighted_sampler':'No weighted sampler','no_class_weights':'No class-weighted loss',
 'no_imbalance_handling':'No imbalance handling','no_label_smoothing':'No label smoothing','no_gradual_unfreeze':'No gradual unfreezing','basic_augmentation':'Basic augmentation only'}
T9['name']=T9.run.map(names)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3),sharey=True)
yp=np.arange(len(T9))[::-1]
for a,col,tt in zip(ax,['val_AUROC','test_AUROC'],['(a) Validation (fold 2)','(b) Test (28 unseen subjects)']):
    c=[ORANGE if r=='basic_augmentation' else BLUE for r in T9.run]
    a.barh(yp,T9[col+'_mean'],xerr=T9[col+'_std'],color=c,height=.62,error_kw=dict(ecolor=TXT2,lw=1,capsize=2))
    a.axvline(T9[col+'_mean'][0],color=TXT2,ls='--',lw=1); a.set_xlim(0.5,0.92); a.set_xlabel('AUROC (mean ± SD, 3 seeds)')
    a.set_title(tt,loc='left',fontsize=10,color=TXT); a.grid(axis='y',visible=False)
    for yy,m in zip(yp,T9[col+'_mean']): a.text(m+0.035,yy,f'{m:.3f}',va='center',fontsize=7,color=TXT)
ax[0].set_yticks(yp); ax[0].set_yticklabels(T9.name)
plt.tight_layout(); plt.savefig(f'{OUT}/FigAbl.png',dpi=300); plt.close()
# Fig4 cells
fig,ax=plt.subplots(figsize=(6.4,2.9))
for (lab,_),col in zip(recs,[BLUE,ORANGE]):
    m=np.array([c[0] for c in curve[lab]]); s=np.array([c[1] for c in curve[lab]])
    ax.plot(ks,m,color=col,lw=2,marker='o',ms=5,mec='white',label=lab+' recipe'); ax.fill_between(ks,m-s,m+s,color=col,alpha=.15,lw=0)
ax.set_xscale('log'); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.set_xlabel('Cells drawn per patient'); ax.set_ylabel('Patient-level AUROC'); ax.set_ylim(.6,1)
ax.legend(frameon=False,fontsize=8,loc='lower right'); plt.tight_layout(); plt.savefig(f'{OUT}/FigCells.png',dpi=300); plt.close()
print('done')
