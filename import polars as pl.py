import polars as pl
import os
import time
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ── Config ──────────────────────────────────────────────────────────────────
PARQUET_DIR = '/chda/data/cms70675_patel/parquet/mbsf'
YEAR_START  = 2008
YEAR_END    = 2019
AGE_MIN     = 65
AGE_MAX     = 85
OUTFILE_MORT = '/chda/project/patel_team/rat884/data/mortality_age_specific_2008_2019.csv'
OUTFILE_DISB = '/chda/project/patel_team/rat884/data/disability_age_specific_2008_2019.csv'

COLS_NEEDED = ['BENE_ID', 'BENE_DEATH_DT', 'AGE_AT_END_REF_YR', 'ENTLMT_RSN_ORIG']

# Disability code: 1 = Originally entitled via disability
DISABILITY_CODE = 1


# ── Single-year function ─────────────────────────────────────────────────────
def process_year(year: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Returns two DataFrames for the given year:
      - age-specific mortality rates (per 1,000)
      - age-specific disability prevalence (%)
    """
    fpath = os.path.join(PARQUET_DIR, f'mbsf_alde_abcd_summary_{year}.parquet')
    print(f"[{year}] Reading: {fpath}")

    # ── 1. Lazy read: columns + age filter pushed down to file reader ─────────
    df = (
        pl.scan_parquet(fpath)
          .select(COLS_NEEDED)
          .filter(
              pl.col('AGE_AT_END_REF_YR').is_not_null() &
              pl.col('AGE_AT_END_REF_YR').is_between(AGE_MIN, AGE_MAX)
          )
          .with_columns([
              pl.col('BENE_DEATH_DT').cast(pl.Datetime, strict=False),
              pl.col('AGE_AT_END_REF_YR').cast(pl.Int32).alias('age'),
              pl.col('ENTLMT_RSN_ORIG').cast(pl.String, strict=False).cast(pl.Int32, strict=False),
          ])
          # ── Death indicator ─────────────────────────────────────────────────
          .with_columns(
              pl.when(
                  pl.col('BENE_DEATH_DT').is_not_null() &
                  (pl.col('BENE_DEATH_DT').dt.year() == year)
              )
              .then(pl.lit(1)).otherwise(pl.lit(0))
              .cast(pl.Int8).alias('died')
          )
          # ── Disability indicator ────────────────────────────────────────────
          .with_columns(
              pl.when(pl.col('ENTLMT_RSN_ORIG') == DISABILITY_CODE)
              .then(pl.lit(1)).otherwise(pl.lit(0))
              .cast(pl.Int8).alias('disabled')
          )
          .collect()
    )

    print(f"  Loaded {len(df):,} rows | "
          f"deaths: {df['died'].sum():,} | "
          f"disabled: {df['disabled'].sum():,}")

    # ── 2. Aggregate by age ──────────────────────────────────────────────────
    agg = (
        df.group_by('age')
          .agg([
              pl.col('BENE_ID').count().alias('n_bene'),
              pl.col('died').sum().alias('n_death'),
              pl.col('disabled').sum().alias('n_disabled'),
          ])
          .sort('age')
          .with_columns(pl.lit(year).cast(pl.Int32).alias('year'))
          .select(['year', 'age', 'n_bene', 'n_death', 'n_disabled'])
    )

    # ── 3. Mortality DataFrame ───────────────────────────────────────────────
    mort = agg.with_columns(
        (pl.col('n_death') / pl.col('n_bene') * 1_00)
        .alias('mortality_rate_per100')
    ).select(['year', 'age', 'n_bene', 'n_death', 'mortality_rate_per100'])

    # ── 4. Disability DataFrame ──────────────────────────────────────────────
    disb = agg.with_columns(
        (pl.col('n_disabled') / pl.col('n_bene') * 100)
        .alias('pct_disabled')
    ).select(['year', 'age', 'n_bene', 'n_disabled', 'pct_disabled'])

    return mort, disb


# ── Loop over years ──────────────────────────────────────────────────────────
st = time.time()

mort_frames, disb_frames = zip(
    *[process_year(yr) for yr in range(YEAR_START, YEAR_END + 1)]
)

mortality_all  = pl.concat(mort_frames).sort(['year', 'age'])
disability_all = pl.concat(disb_frames).sort(['year', 'age'])

print(f"\nTotal time: {time.time() - st:.1f}s")

# ── Sanity checks ─────────────────────────────────────────────────────────────
print("\n--- Mortality: first 10 rows ---")
print(mortality_all.head(10))

print("\n--- Disability: first 10 rows ---")
print(disability_all.head(10))

print("\n--- Disability summary by year ---")
print(
    disability_all
    .group_by('year')
    .agg([
        pl.col('n_bene').sum().alias('total_bene'),
        pl.col('n_disabled').sum().alias('total_disabled'),
        pl.col('pct_disabled').min().alias('pct_min'),
        pl.col('pct_disabled').max().alias('pct_max'),
        pl.col('pct_disabled').mean().alias('pct_mean'),
    ])
    .sort('year')
)

# ── Export ────────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTFILE_MORT), exist_ok=True)
mortality_all.write_csv(OUTFILE_MORT,  float_precision=4)
disability_all.write_csv(OUTFILE_DISB, float_precision=4)
print(f"\nMortality  → {OUTFILE_MORT}")
print(f"Disability → {OUTFILE_DISB}")


# ── Plot ──────────────────────────────────────────────────────────────────────
ages = sorted(mortality_all['age'].unique().to_list())
cmap = cm.get_cmap('RdYlBu_r', len(ages))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

plot_configs = [
    (mortality_all,  'mortality_rate_per100', 'Mortality rate (per 100)', 'Age-specific mortality rate'),
    (disability_all, 'pct_disabled',           'Disabled (%)',               'Age-specific disability prevalence'),
]

for ax, (df, y_col, y_label, title) in zip(axes, plot_configs):
    for i, age in enumerate(ages):
        age_df = df.filter(pl.col('age') == age).sort('year')
        ax.plot(
            age_df['year'].to_list(),
            age_df[y_col].to_list(),
            color=cmap(i), linewidth=1.5
        )
    ax.set_title(f'{title}\n(Medicare, 2008–2019)', fontsize=12)
    ax.set_xlabel('Year', fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_xticks(range(YEAR_START, YEAR_END + 1))
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines[['top', 'right']].set_visible(False)

# Shared colorbar representing age
sm = plt.cm.ScalarMappable(
    cmap=cmap,
    norm=plt.Normalize(vmin=min(ages), vmax=max(ages))
)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes, orientation='vertical', fraction=0.015, pad=0.02)
cbar.set_label('Age', fontsize=11)

plt.suptitle('Medicare beneficiary outcomes by year (2008–2019)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig('mortality_disability_by_year_2008_2019.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot saved to mortality_disability_by_year_2008_2019.png")

# ── New beneficiaries per year ────────────────────────────────────────────────
def compute_new_beneficiaries(year_start: int, year_end: int) -> pl.DataFrame:
    """
    For each year, counts beneficiaries appearing for the first time
    in the dataset (i.e. their earliest year in the study period).
    """
    print("\nComputing new beneficiaries per year...")

    # ── 1. Load only BENE_ID from all years lazily ───────────────────────────
    # Tag each row with its year before collecting
    frames = []
    for yr in range(year_start, year_end + 1):
        fpath = os.path.join(PARQUET_DIR, f'mbsf_alde_abcd_summary_{yr}.parquet')
        yr_df = (
            pl.scan_parquet(fpath)
              .select(['BENE_ID'])
              .with_columns(pl.lit(yr).cast(pl.Int32).alias('year'))
              .collect()
        )
        frames.append(yr_df)
        print(f"  [{yr}] Loaded {len(yr_df):,} BENE_IDs")

    # ── 2. Concatenate and find first year each BENE_ID appears ─────────────
    all_benes = pl.concat(frames)

    first_seen = (
        all_benes
        .group_by('BENE_ID')
        .agg(pl.col('year').min().alias('first_year'))
    )

    # ── 3. Count new beneficiaries per year ──────────────────────────────────
    new_benes = (
        first_seen
        .group_by('first_year')
        .agg(pl.col('BENE_ID').count().alias('n_new_bene'))
        .sort('first_year')
        .rename({'first_year': 'year'})
    )

    # ── 4. Add total beneficiaries per year for context ──────────────────────
    total_per_year = (
        all_benes
        .group_by('year')
        .agg(pl.col('BENE_ID').count().alias('n_total_bene'))
        .sort('year')
    )

    result = (
        new_benes
        .join(total_per_year, on='year', how='left')
        .with_columns(
            (pl.col('n_new_bene') / pl.col('n_total_bene') * 100)
            .alias('pct_new')
        )
        .sort('year')
    )

    return result


# ── Run ───────────────────────────────────────────────────────────────────────
new_benes_all = compute_new_beneficiaries(YEAR_START, YEAR_END)

print("\n--- New beneficiaries per year ---")
print(new_benes_all)

# ── Export ────────────────────────────────────────────────────────────────────
OUTFILE_NEW = '/chda/project/patel_team/rat884/data/new_beneficiaries_2008_2019.csv'
new_benes_all.write_csv(OUTFILE_NEW, float_precision=2)
print(f"\nNew beneficiaries → {OUTFILE_NEW}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

years      = new_benes_all['year'].to_list()
n_new      = new_benes_all['n_new_bene'].to_list()
n_total    = new_benes_all['n_total_bene'].to_list()
pct_new    = new_benes_all['pct_new'].to_list()

# Panel 1: raw counts (new vs total)
axes[0].bar(years, n_total, color='steelblue', alpha=0.4, label='Total beneficiaries')
axes[0].bar(years, n_new,   color='steelblue', alpha=0.9, label='New beneficiaries')
axes[0].set_xlabel('Year', fontsize=11)
axes[0].set_ylabel('Number of beneficiaries', fontsize=11)
axes[0].set_title('New vs total beneficiaries per year\n(Medicare, 2008–2019)', fontsize=12)
axes[0].set_xticks(range(YEAR_START, YEAR_END + 1))
axes[0].tick_params(axis='x', rotation=45)
axes[0].legend(fontsize=10)
axes[0].grid(True, linestyle='--', alpha=0.4, axis='y')
axes[0].spines[['top', 'right']].set_visible(False)

# Panel 2: new beneficiaries as % of total
axes[1].plot(years, pct_new, color='steelblue', linewidth=2, marker='o', markersize=5)
axes[1].fill_between(years, pct_new, alpha=0.15, color='steelblue')
axes[1].set_xlabel('Year', fontsize=11)
axes[1].set_ylabel('New beneficiaries (% of total)', fontsize=11)
axes[1].set_title('New beneficiaries as % of total per year\n(Medicare, 2008–2019)', fontsize=12)
axes[1].set_xticks(range(YEAR_START, YEAR_END + 1))
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(True, linestyle='--', alpha=0.4)
axes[1].spines[['top', 'right']].set_visible(False)

plt.suptitle('Medicare beneficiary enrollment trends (2008–2019)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig('new_beneficiaries_2008_2019.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot saved to new_beneficiaries_2008_2019.png")



# ── Total unique beneficiaries and person-years (2008-2019) ───────────────────
frames = []
for yr in range(YEAR_START, YEAR_END + 1):
    fpath = os.path.join(PARQUET_DIR, f'mbsf_alde_abcd_summary_{yr}.parquet')
    df = (
        pl.scan_parquet(fpath)
          .select(['BENE_ID', 'BENE_DEATH_DT'])
          .with_columns(
              pl.col('BENE_DEATH_DT').cast(pl.String, strict=False).cast(pl.Datetime, strict=False),
              pl.lit(yr).cast(pl.Int32).alias('year'),
          )
          .with_columns(
              pl.when(
                  pl.col('BENE_DEATH_DT').is_not_null() &
                  (pl.col('BENE_DEATH_DT').dt.year() == yr)
              )
              .then((pl.col('BENE_DEATH_DT').dt.ordinal_day() - 1) / 365.25)
              .otherwise(pl.lit(1.0))
              .alias('person_years')
          )
          .collect()
    )
    frames.append(df)

all_data = pl.concat(frames)

total_unique_benes = all_data.select('BENE_ID').unique().height
total_person_years = all_data['person_years'].sum()

print(f"Total unique beneficiaries : {total_unique_benes:,}")
print(f"Total person-years         : {total_person_years:,.1f}")