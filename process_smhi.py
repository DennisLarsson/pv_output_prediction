import pvlib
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

def transpose_plane(df, lat, lon, alt):
    times = df.index.tz_localize('UTC')  # Strång values are instantaneous at full hour UTC

    sp = pvlib.solarposition.get_solarposition(times, lat, lon, altitude=alt)
    dni_extra = pvlib.irradiance.get_extra_radiation(times).to_numpy()

    erbs = pvlib.irradiance.erbs(
        df['G(i)'].to_numpy(),
        sp['apparent_zenith'].to_numpy(),
        times.dayofyear.to_numpy())
    dni, dhi = erbs['dni'], erbs['dhi']

    night = sp['apparent_zenith'].to_numpy() >= 90
    dni[night] = 0.0

    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=42,
        surface_azimuth=180,  # pvlib convention: 180 = south; PVGIS azimuth 0 = south
        solar_zenith=sp['apparent_zenith'].to_numpy(),
        solar_azimuth=sp['azimuth'].to_numpy(),
        dni=dni,
        ghi=df['G(i)'],
        dhi=dhi,
        dni_extra=dni_extra,
        albedo=0.25,
        model='perez',  # Perez is what PVGIS uses internally
    )
    poa_global = poa['poa_global']

    df["PoA"] = poa_global
    df['solar_elevation'] = sp['apparent_elevation'].to_numpy()
    df['azimuth_sin'] = np.sin(np.radians(sp['azimuth'].to_numpy()))
    df['azimuth_cos'] = np.cos(np.radians(sp['azimuth'].to_numpy()))

def process_smhi(filename, lat, lon, alt):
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

    if df['G(i)'].isna().any():
        print("Warning: NaNs still exist in df['G(i)'] after filling long gaps.")

    transpose_plane(df, lat, lon, alt)

    #df['day_of_year'] = df.index.dayofyear
    #df['hour_of_day'] = df.index.hour
    #df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    #df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    #df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    #df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

    X = df[["PoA", 'solar_elevation', 'azimuth_sin', 'azimuth_cos']]

    return X, time
