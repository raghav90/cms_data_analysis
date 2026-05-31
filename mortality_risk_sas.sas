/* ── Config ────────────────────────────────────────────────────────────── */
%let sas_dir   = /chda/data/cms70675_patel/sas/mbsf;
%let file_temp = mbsf_alde_abcd_summary_;
%let year_start = 2008;
%let year_end   = 2019;
%let age_min    = 65;
%let age_max    = 85;
%let outfile    = /chda/project/patel_team/rat884/data/sas_mortality_age_specific_2008_2019.csv;

/* ── Initialize empty output dataset ───────────────────────────────────── */
data mortality_all;
    length year age n_bene n_death 8 mortality_rate_per1000 8;
    stop;
run;

/* ── Loop over years ────────────────────────────────────────────────────── */
%macro run_mortality(year_start=, year_end=);
    %do yr = &year_start. %to &year_end.;

        %put NOTE: Processing year &yr.;

        /* ── 1. Read + filter ───────────────────────────────────────────── */
        data mbsf_subset;
            set "&sas_dir./&file_temp.&yr."
                (keep = BENE_ID BENE_DEATH_DT AGE_AT_END_REF_YR);

            /* Age filter */
            if missing(AGE_AT_END_REF_YR) then delete;
            age = int(AGE_AT_END_REF_YR);
            if age < &age_min. or age > &age_max. then delete;

            /* Death indicator: died in this reference year */
            if not missing(BENE_DEATH_DT) and year(BENE_DEATH_DT) = &yr.
                then died = 1;
            else died = 0;

            keep BENE_ID age died;
        run;

        /* ── 2. Aggregate by age ────────────────────────────────────────── */
        proc summary data = mbsf_subset nway;
            class age;
            var died;
            output out = mortality_&yr. (drop = _TYPE_ _FREQ_)
                n   = n_bene
                sum = n_death;
        run;

        /* ── 3. Compute rate and tag year ───────────────────────────────── */
        data mortality_&yr.;
            set mortality_&yr.;
            mortality_rate_per1000 = (n_death / n_bene) * 1000;
            year = &yr.;
            format mortality_rate_per1000 8.4;
        run;

        /* ── 4. Append to master dataset ────────────────────────────────── */
        proc append base = mortality_all
                    data = mortality_&yr.
                    force;
        run;

        /* ── 5. Clean up year-specific dataset ──────────────────────────── */
        proc datasets library = work nolist;
            delete mbsf_subset mortality_&yr.;
        quit;

        %put NOTE: Finished year &yr. ;

    %end;
%mend run_mortality;

%run_mortality(year_start = &year_start., year_end = &year_end.);

/* ── Sort final dataset ─────────────────────────────────────────────────── */
proc sort data = mortality_all;
    by year age;
run;

/* ── Sanity check ───────────────────────────────────────────────────────── */
proc print data = mortality_all (obs = 30) noobs;
    title "Age-specific mortality rates 2008-2019 (first 30 rows)";
run;

proc means data = mortality_all n min max mean;
    var n_bene n_death mortality_rate_per1000;
    class year;
    title "Summary by year";
run;

/* ── Export to CSV ──────────────────────────────────────────────────────── */
proc export data = mortality_all
    outfile = "&outfile."
    dbms    = csv
    replace;
run;

%put NOTE: Done. Output written to &outfile.;