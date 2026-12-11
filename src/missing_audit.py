"""Characterise observed missingness patterns using only the training partition."""
from scipy.stats import chi2_contingency
from common import DATA, OUT, pd, np


def run():
    raw = pd.read_csv(DATA / 'application_train.csv')
    cleaned = pd.read_pickle(DATA / 'working.pkl')
    tr = raw.loc[cleaned.split.eq('train')]
    groups = ['NAME_INCOME_TYPE', 'FLAG_OWN_CAR', 'NAME_CONTRACT_TYPE']
    rows = []
    for col in tr:
        gap = tr[col].isna()
        row = {'column':col, 'full_missing_pct':raw[col].isna().mean()*100,
               'training_missing_pct':gap.mean()*100}
        if not gap.any():
            row['pattern'] = 'Complete in training'
        else:
            associations = {}
            for group in groups:
                tab = pd.crosstab(tr[group], gap)
                chi = chi2_contingency(tab, correction=False)[0]
                associations[group] = np.sqrt(chi / tab.to_numpy().sum())
            group = max(associations, key=associations.get)
            row.update(strongest_group=group, cramers_v=associations[group])
            if col == 'OWN_CAR_AGE':
                row['pattern'] = 'Structural for non-owners; rare gaps among owners'
            elif col == 'OCCUPATION_TYPE':
                row['pattern'] = 'Structural absence plausible for pensioners; other group-dependent gaps'
            elif associations[group] >= 0.10:
                row['pattern'] = 'Group dependence; compatible with MAR, mechanism unverified'
            else:
                row['pattern'] = 'Weak dependence on checked groups; MCAR unverified'
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'missingness.csv',index=False)


if __name__ == '__main__':
    run()
