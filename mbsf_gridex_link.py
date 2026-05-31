import pandas as pd
import polars as pl
import numpy as np
import os
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed

# Gridex extreme event paths
gridex_county_path = '/chda/project/patel_team/rat884/data/gridex_county'
gridex_zip_path = '/chda/project/patel_team/rat884/data/gridex_zip'

# Gridex file names
gridex_files_county = os.listdir(gridex_county_path)
gridex_files_zip = os.listdir(gridex_zip_path)
fname_temp_county = 'Y{}_S190_T002_impacted_area_variables_intensity_Counties_wideformat_TB.parquet'
fname_temp_zip = 'Y{}_S305_T002_impacted_area_variables_intensity_ZCTAs_wideformat_TB.parquet'

# MBSF files
mbsf_dir = '/chda/data/cms70675_patel/parquet/mbsf'
mbsf_temp = 'mbsf_alde_abcd_summary_{}.parquet'

def process_gridex(df, beneficiary_geoids=None):
    # Extract year and month from event_date

    df = df.with_columns(
        pl.col('GEOID').cast(pl.Utf8).str.zfill(5).alias('GEOID')
    )
    df = df.with_columns([
        pl.col('event_date').cast(pl.Date).dt.year().alias('year'),
        pl.col('event_date').cast(pl.Date).dt.month().alias('month')
    ])
    
    # Group and aggregate
    df_grouped = (
        df
        .group_by(['GEOID', 'event_type', 'year', 'month'])
        .agg([
            pl.col('impacted_to_total_ratio').sum(),
            pl.col('EHCMI_normalized_avg_intensity').sum(),
            pl.col('d_temperature_avg_avg_intensity').sum(),
            pl.col('event_date').count()
        ])
    )
    
    # Get unique values
    gridex_geoids = df_grouped.select('GEOID').unique().to_series().to_list()
    event_types = df_grouped.select('event_type').unique().to_series().to_list()
    years = df_grouped.select('year').unique().to_series().to_list()


    # Use beneficiary GEOIDs if provided, otherwise just gridex GEOIDs
    if beneficiary_geoids is not None:
        # Union of gridex counties and beneficiary counties
        all_geoids = list(set(gridex_geoids) | set(beneficiary_geoids))
        print(f"  GEOIDs in gridex: {len(gridex_geoids):,}")
        print(f"  GEOIDs with beneficiaries: {len(beneficiary_geoids):,}")
        print(f"  GEOIDs after union: {len(all_geoids):,}")
        print(f"  Counties with beneficiaries but no events: {len(set(beneficiary_geoids) - set(gridex_geoids)):,}")
    else:
        all_geoids = gridex_geoids
        
    # Create all combinations using cross joins
    all_geoids = [str(g).zfill(5) for g in all_geoids]

    complete_df = (
        pl.DataFrame({'GEOID': all_geoids})
        .join(pl.DataFrame({'event_type': event_types}), how='cross')
        .join(pl.DataFrame({'year': years}), how='cross')
        .join(pl.DataFrame({'month': list(range(1, 13))}), how='cross')
    )
    
    # Left join and fill with 0
    df_result = (
        complete_df
        .join(df_grouped, on=['GEOID', 'event_type', 'year', 'month'], how='left')
        .fill_null(0)
    )
    
    return df_result


def process_mbsf(yr):
    cnty_cd = ['STATE_CNTY_FIPS_CD_'+str(i).zfill(2) for i in range(1,13)]
    mbsf_read_cols = cnty_cd + ['AGE_AT_END_REF_YR', 'BENE_ID', 'COVSTART', 'BENE_DEATH_DT']

    # Read parquet
    df_mbsf = pl.read_parquet(
        os.path.join(mbsf_dir, mbsf_temp.format(yr)), 
        columns=mbsf_read_cols
    )

    # Filter age >= 65
    df_mbsf = df_mbsf.filter(pl.col('AGE_AT_END_REF_YR') >= 65)


    df_mbsf = df_mbsf.with_columns(pl.col('BENE_ID').cast(pl.Utf8))

    # Forward fill across month columns
    for i in range(1, len(cnty_cd)):
        df_mbsf = df_mbsf.with_columns(
            pl.when(pl.col(cnty_cd[i]).is_null())
            .then(pl.col(cnty_cd[i-1]))
            .otherwise(pl.col(cnty_cd[i]))
            .cast(pl.Utf8)
            .alias(cnty_cd[i])
        )

    # Backward fill across month columns
    for i in range(len(cnty_cd)-2, -1, -1):
        df_mbsf = df_mbsf.with_columns(
            pl.when(pl.col(cnty_cd[i]).is_null())
            .then(pl.col(cnty_cd[i+1]))
            .otherwise(pl.col(cnty_cd[i]))
            .cast(pl.Utf8)
            .alias(cnty_cd[i])
        )

    df_mbsf = df_mbsf.with_columns([
        pl.when(pl.col(col).is_not_null())
          .then(pl.col(col).str.zfill(5))
          .otherwise(None)
          .alias(col)
        for col in cnty_cd
    ])

    # Drop rows where all county code columns are null
    df_mbsf = df_mbsf.drop_nulls(subset=cnty_cd)

    # Rename columns from cnty_cd to 1-12
    rename_map = dict(zip(cnty_cd, [str(_) for _ in range(1, 13)]))

    df_mbsf = df_mbsf.rename(rename_map)

    # Extract month from death date
    df_mbsf = df_mbsf.with_columns(
        pl.col('BENE_DEATH_DT').cast(pl.Date).dt.month().alias('DEATH_MNTH')
    )

    df_mbsf = df_mbsf.with_columns([
                pl.when(pl.col('DEATH_MNTH').is_null() | (pl.col('DEATH_MNTH') > j))
                .then(pl.col(str(j)))
                .otherwise(None)
                .alias(str(j))
                for j in range(1, 13)])

    return df_mbsf



def create_exposure_scores(df_mbsf, gridex_df, year):
    """
    Create event-specific (Heat vs Cold) exposure scores for each beneficiary
    
    Parameters:
    - df_mbsf: Polars DataFrame with columns '1'-'12' (GEOID), BENE_ID, AGE_AT_END_REF_YR
    - gridex_df: Polars DataFrame from gridex_df_county_dict[year]
    - year: Year being processed
    
    Returns:
    - Polars DataFrame with beneficiary-level exposure scores separated by event type
    """
    
    # Step 1: Reshape df_mbsf from wide to long format
    # Convert columns '1'-'12' to long with month and GEOID
    month_cols = [str(i) for i in range(1, 13)]
    
    df_long = (
        df_mbsf
        .select(['BENE_ID', 'AGE_AT_END_REF_YR', 'BENE_DEATH_DT'] + month_cols)  # Select only needed columns
        .unpivot(
            index=['BENE_ID', 'AGE_AT_END_REF_YR', 'BENE_DEATH_DT'],
            on=month_cols,  # Explicitly specify which columns to unpivot
            variable_name='month',
            value_name='GEOID'
        )
        .with_columns(pl.col('month').cast(pl.Int64))  # Convert month to integer
        .filter(pl.col('GEOID').is_not_null())  # Drop null GEOIDs
        .with_columns(pl.lit(year).alias('year'))  # Add year column
    )
    
    print(f"Reshaped {len(df_long)} beneficiary-month records for year {year}")
    
    # Step 2: Left join with gridex data on GEOID, month, year
    df_exposure = (
        df_long
        .join(
            gridex_df,
                on=['GEOID', 'month', 'year'],
            how='left'
        )
    )
    
    # Step 3: Group by BENE_ID, year, and event_type to aggregate
    df_agg = (
        df_exposure
        .group_by(['BENE_ID', 'year', 'event_type', 'AGE_AT_END_REF_YR', 'BENE_DEATH_DT'])
        .agg([
            pl.col('impacted_to_total_ratio').sum(),
            pl.col('d_temperature_avg_avg_intensity').sum(),
            pl.col('EHCMI_normalized_avg_intensity').sum(),
            pl.col('event_date').sum()
        ])
    )
    
    print(f"Aggregated to {len(df_agg)} beneficiary-year-event combinations")
    
    # Step 4: Pivot to have Heat and Cold as separate column groups
    df_pivot = (
        df_agg
        .pivot(
            on='event_type',
            index=['BENE_ID', 'year', 'AGE_AT_END_REF_YR', 'BENE_DEATH_DT'],
            values=['impacted_to_total_ratio', 'd_temperature_avg_avg_intensity', 'EHCMI_normalized_avg_intensity', 
                    'event_date'],
            aggregate_function='first'
        )
        .fill_null(0)  # Fill zeros for missing event types (beneficiary had no exposure to that event type)
    )

    # Step 5: Ensure ALL beneficiaries from MBSF appear in output
    # This catches January deaths and any other edge cases
    all_beneficiaries = (
        df_mbsf
        .select(['BENE_ID', 'AGE_AT_END_REF_YR', 'BENE_DEATH_DT'])
        .with_columns(pl.lit(year).alias('year'))
    )

    df_final = (
        all_beneficiaries
        .join(
            df_pivot.drop('BENE_DEATH_DT') if 'BENE_DEATH_DT' in df_pivot.columns else df_pivot,
            on=['BENE_ID', 'year', 'AGE_AT_END_REF_YR'],
            how='left'
        )
        .with_columns(
            pl.col(pl.Float64, pl.Int64, pl.Float32, pl.Int32).fill_null(0)
        )
    )
    
    # Apply fill_null only to exposure columns, not BENE_DEATH_DT
    exposure_cols = [c for c in df_final.columns if c != 'BENE_DEATH_DT']
    df_final = df_final.with_columns([
        pl.col(c).fill_null(0) for c in exposure_cols 
        if df_final[c].dtype in (pl.Int64, pl.Float64, pl.Int32, pl.Float32)
    ])
    
    print(f"Final output: {len(df_final)} beneficiaries")

    return df_final

# Read and process gridex files
gridex_df_county_dict = {}

# Write path
write_dir = '/chda/project/patel_team/rat884/data/gridex_exposure_score/'
write_fname_temp = 'exposure_score_{}.parquet'


def process_year(yr):
    """Process a single year - must be a standalone function for multiprocessing"""
    print(f"\nProcessing year {yr}")
    
    # Load MBSF first to get beneficiary counties
    df_mbsf = process_mbsf(yr)
    
    # Extract unique GEOIDs where beneficiaries live
    month_cols = [str(i) for i in range(1, 13)]
    beneficiary_geoids = (
        df_mbsf
        .select(month_cols)
        .unpivot(on=month_cols)
        .select('value')
        .drop_nulls()
        .unique()
        .to_series()
        .to_list()
    )
    
    # Load and process gridex
    fname_county = fname_temp_county.format(yr)
    df_county = pl.read_parquet(os.path.join(gridex_county_path, fname_county))
    gridex_df = process_gridex(df_county, beneficiary_geoids=beneficiary_geoids)
    
    # Create exposure scores
    df_exposure = create_exposure_scores(df_mbsf, gridex_df, yr)
    
    # Verify no beneficiaries lost
    n_mbsf = df_mbsf.select('BENE_ID').n_unique()
    n_exposure = df_exposure.select('BENE_ID').n_unique()
    print(f"  Year {yr}: {n_mbsf:,} in MBSF, {n_exposure:,} in exposure output")

    # Diagnostic: Who's missing?
    mbsf_benes = set(df_mbsf.select('BENE_ID').to_series().to_list())
    exposure_benes = set(df_exposure.select('BENE_ID').to_series().to_list())
    missing_benes = mbsf_benes - exposure_benes

    if missing_benes:
        # Sample some missing beneficiaries
        sample_missing = list(missing_benes)[:1000]
        
        # Check their death months
        missing_death_months = (
            df_mbsf
            .filter(pl.col('BENE_ID').is_in(sample_missing))
            .select(['BENE_ID', 'BENE_DEATH_DT', 'DEATH_MNTH'])
        )
        print(f"  Death month distribution of missing beneficiaries:")
        print(missing_death_months.group_by('DEATH_MNTH').len().sort('DEATH_MNTH'))

    if n_mbsf != n_exposure:
        raise ValueError(f"Year {yr}: Lost {n_mbsf - n_exposure:,} beneficiaries!")
    
    # Write
    exp_fname = write_fname_temp.format(yr)
    df_exposure.write_parquet(os.path.join(write_dir, exp_fname))
    print(f"  Year {yr}: Output shape {df_exposure.shape}")
    
    return yr, df_exposure.shape


# Run in parallel
if __name__ == '__main__':
    years = list(range(2008, 2022))
    
    # Adjust max_workers based on available CPU cores and memory
    # Each worker loads large dataframes, so don't use too many
    max_workers = 6  # Start conservative, increase if memory allows
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_year, yr): yr for yr in years}
        
        for future in as_completed(futures):
            yr = futures[future]
            try:
                result_yr, shape = future.result()
                print(f"Completed year {result_yr} with shape {shape}")
            except Exception as e:
                print(f"Year {yr} failed with error: {e}")



