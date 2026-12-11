from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'reports'
FIG = OUT / 'figures'
SEED = 42


def clean(frame):
    """Row-local transformations only. Preserve ID for joining the deliverables."""
    d = frame.copy()
    d['DAYS_EMPLOYED_ANOM'] = d.DAYS_EMPLOYED.eq(365243).astype(int)
    d['DAYS_EMPLOYED'] = d.DAYS_EMPLOYED.mask(d.DAYS_EMPLOYED_ANOM.eq(1))
    for col in ['DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_ID_PUBLISH', 'DAYS_REGISTRATION', 'DAYS_LAST_PHONE_CHANGE']:
        d[col.replace('DAYS_', 'YEARS_SINCE_')] = -d.pop(col) / 365.25
    for col in ['CODE_GENDER', 'ORGANIZATION_TYPE', 'NAME_FAMILY_STATUS']:
        d[col] = d[col].replace(['XNA', 'Unknown'], np.nan)
    return d


def features(frame):
    d = frame.drop(columns=['TARGET','SK_ID_CURR','split'], errors='ignore').copy()
    for name, a, b in [
        ('CREDIT_TO_INCOME','AMT_CREDIT','AMT_INCOME_TOTAL'),
        ('ANNUITY_TO_INCOME','AMT_ANNUITY','AMT_INCOME_TOTAL'),
        ('CREDIT_TO_ANNUITY','AMT_CREDIT','AMT_ANNUITY'),
        ('CREDIT_TO_GOODS','AMT_CREDIT','AMT_GOODS_PRICE'),
        ('INCOME_PER_PERSON','AMT_INCOME_TOTAL','CNT_FAM_MEMBERS')]:
        d[name] = d[a].div(d[b].where(d[b] > 0))
    d['EXT_SCORE_MEAN'] = d.filter(regex='^EXT_SOURCE_').mean(axis=1)
    for c in ['AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY','AMT_GOODS_PRICE','CREDIT_TO_INCOME','ANNUITY_TO_INCOME','CREDIT_TO_ANNUITY','CREDIT_TO_GOODS','INCOME_PER_PERSON']:
        d[c] = np.log1p(d[c])
    return d


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.maps_ = {c:X[c].fillna('__missing__').value_counts(normalize=True) for c in X}
        return self

    def transform(self, X):
        return np.column_stack([X[c].fillna('__missing__').map(m).fillna(0) for c,m in self.maps_.items()])

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.maps_))


def preprocessor(x):
    # Keep fields observed in at least 40% of this training fold.
    keep = x.loc[:, x.isna().mean() <= .60]
    cats = keep.select_dtypes('object')
    high = cats.columns[cats.nunique() > 12].tolist()
    low = cats.columns.difference(high).tolist()
    nums = keep.select_dtypes('number').columns.tolist()
    flags = keep.columns[keep.isna().any()].tolist()
    return ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), nums),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)), low),
        ('freq', make_pipeline(FrequencyEncoder(), StandardScaler()), high),
        ('missing', MissingIndicator(features='all'), flags)
    ], sparse_threshold=0)
