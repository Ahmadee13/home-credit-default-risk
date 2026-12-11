import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from common import DATA, OUT, FIG, np, pd

BLUE, RED = '#196477', '#bd543d'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / (name+'.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


def run():
    from missing_audit import run as audit_missing
    audit_missing()
    d = pd.read_pickle(DATA/'working.pkl')
    tr = d.loc[d.split=='train'].copy()
    audit = {}
    audit['splits'] = d.groupby('split').TARGET.agg(['size','sum','mean']).to_dict('index')
    audit['sentinels'] = int(d.DAYS_EMPLOYED_ANOM.sum())
    raw = pd.read_csv(DATA/'application_train.csv',usecols=['CODE_GENDER','ORGANIZATION_TYPE','NAME_FAMILY_STATUS'])
    audit['rare'] = {c:int(raw[c].isin(['Unknown','XNA']).sum()) for c in raw}
    audit['car_missing'] = tr.groupby('FLAG_OWN_CAR').OWN_CAR_AGE.apply(lambda x:x.isna().mean()).to_dict()
    audit['occupation_missing'] = tr.groupby('NAME_INCOME_TYPE').OCCUPATION_TYPE.apply(lambda x:x.isna().mean()).to_dict()
    audit['outliers']={}
    for c in ['AMT_INCOME_TOTAL','AMT_CREDIT']:
        a=tr[c]
        q1,q3=a.quantile([.25,.75])
        iqr=q3-q1
        audit['outliers'][c]=dict(q1=q1,q3=q3,p99=a.quantile(.99),maximum=a.max(),flagged=int(((a<q1-1.5*iqr)|(a>q3+1.5*iqr)).sum()))
    totals=tr.TARGET.value_counts().sort_index()
    fig,ax=plt.subplots(figsize=(6.6,2.25))
    bars=ax.barh(['On time (0)','Payment difficulty (1)'],totals,color=[BLUE,RED])
    ax.bar_label(bars,labels=[f'{v:,}  ({v/len(tr):.1%})' for v in totals],padding=4)
    ax.set_xlim(0,len(tr)*1.18)
    ax.set_xlabel('Training applications')
    save(fig,'target')
    fig,axs=plt.subplots(1,3,figsize=(9,2.7))
    for ax,c,label in zip(axs,['EXT_SOURCE_2','YEARS_SINCE_BIRTH','AMT_CREDIT'],['External score 2','Age (years)','Credit amount (log10)']):
        for y,color in [(0,BLUE),(1,RED)]:
            a=tr.loc[tr.TARGET==y,c].dropna()
            if c=='AMT_CREDIT': a=np.log10(a)
            bounds=(0,1) if c=='EXT_SOURCE_2' else ((20,70) if c=='YEARS_SINCE_BIRTH' else (4.4,6.7))
            ax.hist(a,bins=30,range=bounds,density=True,histtype='step',lw=1.6,color=color,label=f'Target {y}')
        ax.set_xlabel(label)
    axs[0].set_ylabel('Density')
    axs[0].legend()
    save(fig,'continuous')
    fig,axs=plt.subplots(1,2,figsize=(9,3.1))
    for c,ax in zip(['NAME_CONTRACT_TYPE','NAME_EDUCATION_TYPE'],axs):
        g=tr.groupby(c).TARGET.agg(['size','mean']).sort_values('mean')
        g.to_csv(OUT/(c+'.csv'))
        bars=ax.barh(g.index,g['mean']*100,color=BLUE)
        ax.bar_label(bars,labels=[f'{v:.1%}  n={n:,}' for n,v in g.itertuples(index=False)],fontsize=7,padding=3)
        ax.set_xlim(0,max(g['mean'])*100*1.9)
        ax.set_xlabel('Payment difficulty (%)')
    save(fig,'categorical')
    ct=pd.crosstab(tr.NAME_EDUCATION_TYPE,tr.TARGET)
    chi,p,df,_=chi2_contingency(ct)
    audit['chi']=[chi,p,int(df),np.sqrt(chi/ct.to_numpy().sum())]
    nums=tr.drop(columns='SK_ID_CURR').select_dtypes('number')
    cor=nums.corr()
    target=cor.TARGET.drop('TARGET').dropna().sort_values()
    target.to_csv(OUT/'target_correlations.csv', index_label='predictor')
    pairs=cor.drop(index='TARGET',columns='TARGET')
    pairs=pairs.where(np.triu(np.ones(pairs.shape),1).astype(bool)).stack().dropna()
    pairs.loc[pairs.abs().sort_values(ascending=False).index].to_csv(OUT/'predictor_correlations.csv',header=['pearson_r'], index_label=['first','second'])
    selected=list(target.head(4).index)+['TARGET']+list(target.tail(4).index)
    fig,ax=plt.subplots(figsize=(6.6,4.0))
    heat=cor.loc[selected,selected]
    im=ax.imshow(heat,cmap='RdBu_r',vmin=-1,vmax=1)
    names=[s.replace('YEARS_SINCE_','YRS_') for s in selected]
    ax.set_xticks(range(len(names)),names,rotation=40,ha='right',fontsize=7)
    ax.set_yticks(range(len(names)),names,fontsize=7)
    fig.colorbar(im,ax=ax,label='Pearson r')
    save(fig,'heatmap')
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':
    run()
