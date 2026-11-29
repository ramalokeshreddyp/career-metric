import pandas as pd

DSA_STR_MAP = {'Poor': 0, 'Average': 1, 'Good': 2, 'Excellent': 3}

def fix_dsa(v):
    s = str(v).strip()
    if s in DSA_STR_MAP:
        return DSA_STR_MAP[s]
    try:
        return int(float(s))
    except Exception:
        return 1  # fallback: Average

files = [
    'data/student_profiles.csv',
    'data/train.csv',
    'data/val.csv',
    'data/test.csv',
]

for fname in files:
    df = pd.read_csv(fname)
    df['dsa_rating'] = df['dsa_rating'].apply(fix_dsa)
    df.to_csv(fname, index=False)
    uniq = sorted(df['dsa_rating'].unique())
    print(f'Fixed {fname}: unique dsa_rating = {uniq}')

print('All files fixed.')
