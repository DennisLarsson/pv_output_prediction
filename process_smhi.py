import pandas as pd
import numpy as np

def fill_long_gaps(s, n_days=1):
    """Fill NaNs with the same hour from up to n_days before and after.
    One pass per distance k, so nearest days are used first: after
    k=1 fills what it can, k=2 only targets what is still NaN, etc."""
    s = s.copy()
    for k in range(1, n_days + 1):
        if not s.isna().any():
            break
        candidates = pd.concat(
            [s.shift(24 * k), s.shift(-24 * k)], axis=1
        ).mean(axis=1)   # NaN-aware mean over available sides
        s = s.fillna(candidates)
    return s

def process_smhi(filename):
    df = pd.read_csv(filename, sep=" ", names=("YY", "MM", "DD", "TT", "G(i)"))

    df['datetime'] = (
            df['YY'].astype(str) +
            df['MM'].astype(str).str.zfill(2) +
            df['DD'].astype(str).str.zfill(2) + ':' +
            df['TT'].astype(str).str.zfill(2)
    )
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y%m%d:%H')
    time = df['datetime'].copy()

    df.set_index('datetime', inplace=True)

    df["G(i)"] = df["G(i)"].replace(-999.0, np.nan)
    df["G(i)"] = fill_long_gaps(df["G(i)"], n_days=1)

    df['day_of_year'] = df.index.dayofyear
    df['hour_of_day'] = df.index.hour
    df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

    X = df[['G(i)', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos']]

    return X, time
