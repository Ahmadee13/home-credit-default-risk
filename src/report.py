import json
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score
from explore import plt, BLUE, RED, save
from common import DATA, OUT, FIG, np, pd


def run():
    a=json.loads((OUT/'audit.json').read_text())
    diag=json.loads((OUT/'diagnostics.json').read_text())
    ols=diag['ols']
    scores=pd.read_pickle(DATA/'scores.pkl')
    board=pd.read_csv(OUT/'leaderboard.csv').set_index('key')
    coef=pd.read_csv(OUT/'coefficients.csv',index_col=0)
    cv=pd.read_csv(OUT/'cv.csv')
    missing=pd.read_csv(OUT/'missingness.csv',index_col=0)
    target=pd.read_csv(OUT/'target_correlations.csv',index_col=0).iloc[:,0]
    pairs=pd.read_csv(OUT/'predictor_correlations.csv')
    winner=board.index[0]
    bestlog=next(k for k in board.index if k in coef)
    ridge=next(k for k in coef if k.startswith('ridge'))
    odds=coef[bestlog]
    fig,axs=plt.subplots(1,2,figsize=(9,3.45))
    for key,row in board.iterrows():
        y=scores.actual
        p=scores[key]
        fpr,tpr,_=roc_curve(y,p)
        prec,rec,_=precision_recall_curve(y,p)
        axs[0].plot(fpr,tpr,label=row.model,alpha=.86)
        axs[1].plot(rec,prec,alpha=.86)
    axs[0].plot([0,1],[0,1],'--',c='grey',lw=.8)
    axs[1].axhline(y.mean(),ls='--',c='grey',lw=.8)
    axs[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves')
    axs[0].legend(fontsize=6,loc='lower right')
    axs[1].set(xlabel='Recall',ylabel='Precision',title='Precision-recall curves',ylim=(0,1))
    save(fig,'curves')
    residual=scores.actual-scores.ols
    by=pd.DataFrame({'fitted':scores.ols,'residual':residual}).groupby(pd.qcut(scores.ols,10),observed=True).agg({'fitted':'mean','residual':'var'})
    fig,ax=plt.subplots(figsize=(6.5,2.4))
    ax.plot(by.fitted,by.residual,'o-',color=BLUE)
    ax.set(xlabel='Mean OLS prediction in each test decile',ylabel='Residual variance')
    save(fig,'ols')
    flow=[]
    def p(s,size=10,color='#263846'):
        flow.append(Paragraph(s,ParagraphStyle('text',fontName='Helvetica',fontSize=size,leading=size*1.38,textColor=colors.HexColor(color),spaceAfter=7)))
    def h(s):
        flow.append(Paragraph(s,ParagraphStyle('heading',fontName='Helvetica-Bold',fontSize=14,leading=17,textColor=colors.HexColor(BLUE),spaceBefore=7,spaceAfter=6)))
    def page(k,title):
        if flow: flow.append(PageBreak())
        p(k.upper(),9,BLUE)
        flow.append(Paragraph(title,ParagraphStyle('title',fontName='Helvetica-Bold',fontSize=25,leading=29,textColor=colors.HexColor('#173440'),spaceAfter=14)))
    def img(name,w=164):
        im=Image(str(FIG/(name+'.png')))
        im.drawHeight*=w*mm/im.drawWidth
        im.drawWidth=w*mm
        flow.append(im)
    def table(rows,widths):
        cells=[]
        for i,row in enumerate(rows):
            cells.append([Paragraph(escape(str(v)),ParagraphStyle('cell',fontName='Helvetica-Bold' if i==0 else 'Helvetica',fontSize=8.5,leading=11,textColor=colors.white if i==0 else colors.HexColor('#243c47'))) for v in row])
        tab=Table(cells,colWidths=[w*mm for w in widths],hAlign='LEFT',repeatRows=1)
        tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(BLUE)),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eff5f5'),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        flow.extend([tab,Spacer(1,4*mm)])
    page('Data Science / Fall 2026','Home Credit Default Risk')
    h('Work distribution')
    p('Group responsibilities for the analysis, repository review and viva preparation.')
    table([['Member','Roll number','Assigned responsibilities'],
           ['Muhammad Ahmad','23F-0558','Lead the file and missingness audits, anomaly fixes, stratified split, EDA and statistical testing. Review leakage controls and explain the cleaning decisions.'],
           ['Jahanzaib Ahmad','23F-0549','Lead feature engineering, fold preprocessing, model fitting, threshold tuning and error analysis. Review the leaderboard and explain the model comparisons.'],
           ['Both members','Group review','Reproduce the notebook, review code and figures, check the consolidated report, and prepare to demonstrate the full pipeline.']],[37,28,103])
    h('Prediction question')
    p('For each application, estimate the probability of payment difficulty (TARGET = 1). The data dictionary defines this event using lateness on early instalments. TARGET = 0 covers the other applications.')
    h('Evaluation design')
    p('Five-fold training ROC-AUC ranks classifiers. The validation set determines the decision threshold for each model. A separate labelled test set measures discrimination, class-1 performance and calibration.')
    page('01 / Data cleaning','File checks and split')
    table([['File supplied','Rows','Columns','Use'],['application_train.csv','307,511','122','Labelled applications'],['application_test.csv','48,744','121','Unlabelled applications'],['HomeCredit_columns_description.csv','219','5','Field definitions']],[74,21,21,52])
    p('The two application files match the brief. IDs are unique within each file and disjoint across files. Removing TARGET gives the same ordered schema in both files. SK_ID_CURR is retained for traceability and excluded from model inputs.')
    table([['Stratified partition','Applications','Target = 1','Event rate']]+[[s,f"{a['splits'][s]['size']:,}",f"{a['splits'][s]['sum']:,}",f"{a['splits'][s]['mean']:.2%}"] for s in ['train','validation','test']],[52,38,38,40])
    h('Sentinels and categorical codes')
    p(f"The labelled file contains {a['sentinels']:,} DAYS_EMPLOYED values equal to 365243. Save their indicator, then replace the sentinel with a null. Divide negative day offsets by -365.25 to obtain age, employment duration and time since registration, ID publication and phone change.")
    p('Unknown codes mapped to null in the labelled file: '+', '.join(f'{c} ({v:,})' for c,v in a['rare'].items())+'. Valid small categories remain available to the encoder.')
    h('Outlier audit on training applications')
    table([['Amount','Q1','Q3','99th percentile','Maximum','Outside IQR fences']]+[[c.replace('AMT_',''),*[f"{v[k]:,.0f}" for k in ['q1','q3','p99','maximum','flagged']]] for c,v in a['outliers'].items()],[32,24,24,30,31,27])
    p('Fences are Q1 - 1.5 IQR and Q3 + 1.5 IQR. Positive monetary amounts and ratios use log(1+x) to compress the right tail while retaining high-value applications.')
    page('01 / Data cleaning','Missingness decisions')
    table([['Most incomplete raw fields','Missing in training']]+[[c,f'{v:.2f}%'] for c,v in missing.training_missing_pct.nlargest(7).items()],[105,63])
    p('The full per-column audit is in reports/missingness.csv. Every fold independently drops fields above 60% missingness. With fewer than two observed values per five records, median filling would make most entries identical. The cutoff is a design choice; heavily missing fields can still carry signal.')
    h('Which absences carry information?')
    p(f"Structural absence: car age is missing for {a['car_missing']['N']:.1%} of non-owners and {a['car_missing']['Y']:.1%} of owners. A non-owner has no applicable car age. The ownership field retains that distinction if the age column is dropped.")
    p(f"Observed-group dependence: occupation is missing for {a['occupation_missing']['Pensioner']:.1%} of pensioners and {a['occupation_missing']['Working']:.1%} of working applicants. This is compatible with structural absence or a missing-at-random (MAR) process conditional on employment status.")
    p("MCAR would require missingness to be independent of observed and unobserved values. No column can be certified MCAR from these observations alone. The column audit records the strongest Cramer's V for missingness versus income type, car ownership or loan type. V >= 0.10 marks group dependence for screening; it does not prove MAR.")
    h('Model-ready values')
    p('For retained fields, fit numeric medians and low-cardinality category modes on the fold-training rows. Emit binary indicators for fields with observed training gaps. High-cardinality categories include a missing bucket. Cleaned CSVs preserve the original gaps so that these learned replacements can be refitted for each fold.')
    page('02 / Exploratory analysis','Who experiences payment difficulty?')
    img('target',150)
    rate=a['splits']['train']['mean']
    p(f'An always-zero classifier gets (TN + TP) / N = {1-rate:.2%} training accuracy while detecting 0 of the {a["splits"]["train"]["sum"]:,} payment difficulties. ROC-AUC measures ranking over thresholds; precision and recall quantify the review workload and missed events.')
    img('continuous',168)
    p('The event group is more concentrated at lower external scores and younger ages. Credit amounts overlap substantially between classes. Histograms normalize each class separately so the majority does not dominate the comparison.')
    img('categorical',162)
    ed=pd.read_csv(OUT/'NAME_EDUCATION_TYPE.csv')
    hi=ed.iloc[-1]
    lo=ed.iloc[0]
    p(f"Cash loans show an 8.3% difficulty rate, versus 5.5% for revolving loans. Education groups range from {lo['mean']:.1%} ({lo.iloc[0]}, n={lo['size']:,}) to {hi['mean']:.1%} ({hi.iloc[0]}, n={hi['size']:,}). Small categories give less stable rates. Pearson chi-square for education versus TARGET: {a['chi'][0]:.1f}, df={a['chi'][2]}, p < 0.001, Cramer's V={a['chi'][3]:.3f}. The association is modest.")
    page('02 / Exploratory analysis','Correlation and redundancy')
    table([['Lowest Pearson r','r','Highest Pearson r','r']]+[[c,f'{v:.3f}',k,f'{z:.3f}'] for (c,v),(k,z) in zip(target.head(5).items(),target.tail(5).iloc[::-1].items())],[66,18,66,18])
    img('heatmap',134)
    top=pairs.iloc[0]
    p(f"Correlations use pairwise observed training data. {top.iloc[0]} and {top.iloc[1]} are strongly associated (r={top.iloc[2]:.3f}). Repeated building measurements and related credit fields can make individual regression coefficients unstable. Ridge penalization shares weight across related predictors.")
    page('03 / Feature engineering','Repayment capacity and encoding')
    table([['Engineered predictor','Calculation and rationale'],
    ['CREDIT_TO_INCOME','Credit / income. Measures requested borrowing relative to income.'],
    ['ANNUITY_TO_INCOME','Annuity / income. Approximates the size of a payment relative to reported income.'],
    ['CREDIT_TO_ANNUITY','Credit / annuity. A repayment-length proxy; interest and instalment frequency are unavailable.'],
    ['CREDIT_TO_GOODS','Credit / goods price. Captures the financed amount relative to purchase value.'],
    ['INCOME_PER_PERSON','Income / family size. Approximates resources available per household member.'],
    ['EXT_SCORE_MEAN','Mean of available external scores. Combines signals when only some scores are present.']],[57,111])
    p('Nonpositive denominators yield missing ratios. The five ratios use log(1+x); a row without any external score retains a missing aggregate. All six are computed row by row.')
    h('Fold-specific transformations')
    p('The ColumnTransformer one-hot encodes categorical fields with up to 12 observed levels. The first level is the reference, and unseen levels yield all zeros. Higher-cardinality fields, including ORGANIZATION_TYPE, use their training-fold frequency. Unseen values receive frequency zero. Numeric and frequency inputs are standardized.')
    h('Imbalance strategy')
    p('Keep the original prevalence for probability estimation. Use stratified partitions and folds. For each classifier choose the threshold that maximizes class-1 F1 on validation. F1 balances precision and recall without assuming an undocumented financial cost.')
    page('04 / Classification','Why OLS fails')
    p('Fit an OLS diagnostic to income, credit, age and external scores 2 and 3. Use raw monetary units to expose leverage, with training medians for missing predictors.')
    table([['Held-out diagnostic','Result'],['Prediction range',f"{ols['min']:.4f} to {ols['max']:.4f}"],['Predictions outside [0, 1]',f"{ols['outside']:,} of {len(scores):,}"],['Income slope per 100,000 units',f"{ols['income_coef_per_100k']:.5f} with all rows; {ols['trimmed_coef_per_100k']:.5f} after excluding {ols['excluded']:,} training incomes at or above the 99.9th percentile."]],[82,86])
    img('ols',150)
    p(f"Residual variance changes from {by.residual.iloc[0]:.3f} in the lowest fitted decile to {by.residual.iloc[-1]:.3f} in the highest. For a Bernoulli outcome conditional variance is p(1-p). The linear fit allows impossible probabilities and its income slope depends on extreme observations. Logistic regression constrains predictions to [0, 1].")
    h('Classification benchmarks')
    p('Compare weak-penalty logistic regression, Ridge, Lasso, a depth-5 tree, a 40-tree random forest and histogram gradient boosting. The forest uses depth 14, 65% bootstrap samples and leaves of at least 30 applications. Boosting uses 100 iterations and up to 15 leaves. All classifiers use original class frequencies.')
    page('04-05 / Model evaluation','Classifier leaderboard')
    p('Ranked by mean training-fold ROC-AUC. SD uses the five stratified fold scores. Ridge uses the same folds to choose C, so its CV score includes model selection. The separate test score evaluates the selected configuration.')
    table([['Model / regularization','CV AUC ± SD','Test AUC','Log-loss','Brier']]+[[r.model,f'{r.cv_mean:.4f} ± {r.cv_std:.4f}',f'{r.test_auc:.4f}',f'{r.logloss:.4f}',f'{r.brier:.4f}'] for _,r in board.iterrows()],[59,39,24,24,22])
    p('Class-1 metrics below use the same model order. Each tuned cutoff maximizes validation F1. Precision is reported as zero when a model flags no positives.')
    table([['Model','At 0.50: P / R / F1','Cutoff','Tuned: P / R / F1']]+[[r.model,' / '.join(f'{r["default_"+n]:.3f}' for n in ['precision','recall','f1']),f'{r.threshold:.3f}',' / '.join(f'{r["tuned_"+n]:.3f}' for n in ['precision','recall','f1'])] for _,r in board.iterrows()],[54,49,19,46])
    img('curves',169)
    p(f"The CV winner is {board.loc[winner,'model']}. Its test average precision is {average_precision_score(scores.actual,scores[winner]):.3f}; random ranking has expected precision near {scores.actual.mean():.3f}.")
    page('05-06 / Explanation and documentation','Coefficients and decision errors')
    h('Regularization and shrinkage')
    grid=cv[cv.key.str.startswith('ridge')].groupby('key').auc.mean()
    z=int((coef.l1==0).sum())
    p('Ridge search (C / mean training CV AUC): '+', '.join(f'{k[5:]} / {v:.4f}' for k,v in grid.items())+f". Selected C={ridge[5:]}. The coefficient L2 norm changes from {np.linalg.norm(coef.weak):.2f} at C=100 to {np.linalg.norm(coef[ridge]):.2f} at the selected C. Lasso sets {z} of {len(coef)} coefficients to zero. Examples: "+', '.join(s.split('__',1)[-1] for s in coef.index[coef.l1.eq(0)][:4])+'. The coefficient CSV lists every predictor.')
    candidates=['num__EXT_SOURCE_2','num__YEARS_SINCE_BIRTH','num__ANNUITY_TO_INCOME','num__CREDIT_TO_GOODS','num__EXT_SCORE_MEAN']
    h('Odds ratios for the CV-winning logistic model')
    table([['Predictor','Odds ratio','Conditional change in odds per +1 SD']]+[[s[5:],f'{np.exp(odds[s]):.3f}',f'{100*(np.exp(odds[s])-1):+.1f}%'] for s in candidates],[64,30,74])
    p(f"{board.loc[bestlog,'model']} gives these conditional associations. Units are one training standard deviation of the processed predictor, including log transforms where used. Correlated external scores and their mean complicate individual interpretation. These coefficients measure association.")
    h('Errors at the selected operating point')
    for tag,title in [('default','0.50'),('tuned','validation-tuned cutoff')]:
        (tn,fp),(fn,tp)=diag[winner+'_'+tag]
        p(f'At {title}, {board.loc[winner,"model"]} flags {tp+fp:,} applications: {tp:,} true positives and {fp:,} false positives. It misses {fn:,} difficulties and correctly clears {tn:,} other applications.')
    p('Lowering the cutoff can bring more struggling applicants into review while increasing unnecessary reviews. The holdout is a random partition of one labelled dataset; future cohorts could differ.')
    h('Reproduction and viva')
    p('The README gives the dataset download and run order; the notebook follows each phase and displays the fitted results. The labelled test partition supplies all test metrics. The separate unlabelled file is included in cleaned form.')
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8)
        canvas.setFillColor(colors.HexColor('#506671'))
        canvas.drawString(20*mm,12*mm,'Home Credit Default Risk   /   Fall 2026')
        canvas.drawRightString(190*mm,12*mm,str(doc.page))
    SimpleDocTemplate(str(OUT/'Home_Credit_Report.pdf'),pagesize=A4,rightMargin=20*mm,leftMargin=20*mm,topMargin=16*mm,bottomMargin=18*mm,title='Home Credit Default Risk').build(flow,onFirstPage=footer,onLaterPages=footer)


if __name__=='__main__':
    run()
