import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, precision_recall_curve, precision_recall_fscore_support,
                             log_loss, brier_score_loss, confusion_matrix)
from common import DATA, OUT, SEED, features, preprocessor

LABELS = {'weak':'Logistic, L2 C=100', 'l1':'Logistic, L1 C=0.002',
          'tree':'Decision tree, depth 5', 'forest':'Random forest, 40 trees',
          'boost':'Histogram gradient boosting'}
GRID = [.001,.01,.1]
for c in GRID:
    LABELS[f'ridge{c}'] = f'Logistic, L2 C={c}'


def models():
    return {'weak':LogisticRegression(C=100,max_iter=600),
            **{f'ridge{c}':LogisticRegression(C=c,max_iter=600) for c in GRID},
            'l1':LogisticRegression(C=.002,l1_ratio=1,solver='liblinear',max_iter=250,random_state=SEED),
            'tree':DecisionTreeClassifier(max_depth=5,min_samples_leaf=100,random_state=SEED),
            'forest':RandomForestClassifier(n_estimators=40,max_depth=14,min_samples_leaf=30,max_samples=.65,n_jobs=4,random_state=SEED),
            'boost':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=SEED)}


def run():
    from threadpoolctl import threadpool_limits
    d = pd.read_pickle(DATA/'working.pkl')
    x, y = features(d), d.TARGET
    train_idx, validation_idx, test_idx = [np.flatnonzero(d.split==s) for s in ['train','validation','test']]
    info={}
    # OLS diagnostic on deliberately interpretable raw-unit inputs; evaluate on the same holdout.
    from sklearn.impute import SimpleImputer
    cols=['AMT_INCOME_TOTAL','AMT_CREDIT','YEARS_SINCE_BIRTH','EXT_SOURCE_2','EXT_SOURCE_3']
    imp=SimpleImputer(strategy='median')
    train_inputs=imp.fit_transform(d.iloc[train_idx][cols])
    test_inputs=imp.transform(d.iloc[test_idx][cols])
    ols=LinearRegression().fit(train_inputs,y.iloc[train_idx])
    ols_predictions=ols.predict(test_inputs)
    mask=train_inputs[:,0] < np.quantile(train_inputs[:,0],.999)
    trimmed=LinearRegression().fit(train_inputs[mask],y.iloc[train_idx].to_numpy()[mask])
    info['ols']={'min':ols_predictions.min(),'max':ols_predictions.max(),'outside':int(((ols_predictions<0)|(ols_predictions>1)).sum()),'income_coef_per_100k':float(ols.coef_[0]*1e5),'trimmed_coef_per_100k':float(trimmed.coef_[0]*1e5),'excluded':int((~mask).sum())}
    results = []
    for fold,(fold_train_idx,fold_eval_idx) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(train_idx,y.iloc[train_idx]),1):
        print('CV fold',fold,flush=True)
        fold_train_idx,fold_eval_idx=train_idx[fold_train_idx],train_idx[fold_eval_idx]
        fit=x.iloc[fold_train_idx]
        prep=preprocessor(fit)
        train_matrix=prep.fit_transform(fit).astype('float32')
        fold_matrix=prep.transform(x.iloc[fold_eval_idx]).astype('float32')
        for k,estimator in models().items():
            with threadpool_limits(3):
                estimator.fit(train_matrix,y.iloc[fold_train_idx])
                fold_probability=estimator.predict_proba(fold_matrix)[:,1]
            results.append((k,fold,roc_auc_score(y.iloc[fold_eval_idx],fold_probability)))
        del train_matrix,fold_matrix,fit
    cv=pd.DataFrame(results,columns=['key','fold','auc'])
    cv.to_csv(OUT/'cv.csv',index=False)
    stats=cv.groupby('key').auc.agg(['mean',lambda folds: folds.std(ddof=0)])
    ridge=stats.loc[[f'ridge{c}' for c in GRID],'mean'].idxmax()
    keys=['weak',ridge,'l1','tree','forest','boost']
    prep=preprocessor(x.iloc[train_idx])
    train_matrix=prep.fit_transform(x.iloc[train_idx]).astype('float32')
    validation_matrix=prep.transform(x.iloc[validation_idx]).astype('float32')
    test_matrix=prep.transform(x.iloc[test_idx]).astype('float32')
    scores={}
    coefficients={}
    rows=[]
    for k in keys:
        estimator=models()[k]
        with threadpool_limits(3):
            estimator.fit(train_matrix,y.iloc[train_idx])
            validation_probability=estimator.predict_proba(validation_matrix)[:,1]
            test_probability=estimator.predict_proba(test_matrix)[:,1]
        prec,rec,cut=precision_recall_curve(y.iloc[validation_idx],validation_probability)
        f=2*prec[:-1]*rec[:-1]/np.maximum(prec[:-1]+rec[:-1],1e-12)
        t=cut[np.argmax(f)]
        if hasattr(estimator,'coef_'): coefficients[k]=estimator.coef_[0]
        scores[k]=test_probability
        row=dict(key=k,model=LABELS[k],cv_mean=stats.loc[k].iloc[0],cv_std=stats.loc[k].iloc[1],test_auc=roc_auc_score(y.iloc[test_idx],test_probability),threshold=t,logloss=log_loss(y.iloc[test_idx],test_probability),brier=brier_score_loss(y.iloc[test_idx],test_probability))
        for tag,threshold in [('default',.5),('tuned',t)]:
            pred=test_probability>=threshold
            vals=precision_recall_fscore_support(y.iloc[test_idx],pred,average='binary',zero_division=0)[:3]
            row.update({f'{tag}_{n}':value for n,value in zip(['precision','recall','f1'],vals)})
            info[k+'_'+tag]=confusion_matrix(y.iloc[test_idx],pred).tolist()
        rows.append(row)
    board=pd.DataFrame(rows).sort_values('cv_mean',ascending=False)
    board.to_csv(OUT/'leaderboard.csv',index=False)
    coef=pd.DataFrame(coefficients,index=prep.get_feature_names_out())
    coef.index.name='predictor'
    coef.to_csv(OUT/'coefficients.csv')
    pd.DataFrame({'actual':y.iloc[test_idx].to_numpy(),'ols':ols_predictions,**scores}).to_pickle(DATA/'scores.pkl')
    (OUT/'diagnostics.json').write_text(json.dumps(info,indent=2))
    print(board.to_string(index=False),flush=True)


if __name__=='__main__':
    run()
