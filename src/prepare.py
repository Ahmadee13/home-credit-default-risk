from sklearn.model_selection import train_test_split
from common import DATA, OUT, SEED, clean, pd


def run():
    raw=pd.read_csv(DATA/'application_train.csv')
    other=pd.read_csv(DATA/'application_test.csv')
    dictionary=pd.read_csv(DATA/'HomeCredit_columns_description.csv',encoding='latin1')
    assert raw.shape==(307511,122) and other.shape==(48744,121)
    assert raw.SK_ID_CURR.is_unique and other.SK_ID_CURR.is_unique
    assert set(raw.SK_ID_CURR).isdisjoint(other.SK_ID_CURR)
    assert raw.columns.drop('TARGET').equals(other.columns) and set(raw.TARGET)=={0,1}
    print('Dictionary',dictionary.shape,flush=True)
    tr,hold=train_test_split(raw.index,test_size=.30,stratify=raw.TARGET,random_state=SEED)
    va,te=train_test_split(hold,test_size=.5,stratify=raw.loc[hold,'TARGET'],random_state=SEED)
    d=clean(raw)
    d['split']='train'
    d.loc[va,'split']='validation'
    d.loc[te,'split']='test'
    d.to_pickle(DATA/'working.pkl')
    pd.DataFrame({'full_missing_pct':raw.isna().mean()*100,'training_missing_pct':raw.loc[tr].isna().mean()*100}).to_csv(OUT/'missingness.csv',index_label='column')
    d.to_csv(DATA/'cleaned_labelled.csv.gz',index=False,compression={'method':'gzip','compresslevel':2})
    clean(other).to_csv(DATA/'cleaned_unlabelled.csv.gz',index=False,compression={'method':'gzip','compresslevel':2})


if __name__=='__main__':
    run()
