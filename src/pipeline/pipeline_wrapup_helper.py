

import os
import sys
import time
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm
pd.options.mode.chained_assignment = None
import matplotlib.pyplot as plt
import json

from src.pipeline.pipeline_constants import METADATA_SUBSET_DIR_PATH, OUTPUT_DIR_PATH, \
    CUTOFF_DIR_PATH, AEIDS_LIST_PATH, OUTPUT_COMPOUNDS_DIR_PATH, FILE_FORMAT, METADATA_DIR_PATH, DATA_DIR_PATH
from src.pipeline.pipeline_constants import ROOT_DIR
from src.pipeline.pipeline_helper import load_config, query_db
from src.pipeline.models.helper import get_mad
#from src.pipeline.pipeline_wrapup_helper import ice_curation_and_cytotoxicity_handling, \
#    save_merged, groupb_by_compounds, group_by_aeids


# Calculate percentage and count of each value to display on pie
def autopct_format(values):
        def my_format(pct):
            total = sum(values)
            val = int(round(pct*total/100.0))
            return '{:.1f}% ({v:d})'.format(pct, v=val)
        return my_format

# Plot a pie chart overview of a given 
def plot_tmp_pie(p,df,path="default"):
    fig, ax = plt.subplots(1,1,figsize=(10,6))
    #sns.countplot(x="fate",data=assay_component_info_full)
    s = df[p].value_counts()
    plt.pie(s,labels = s.index, autopct=autopct_format(s))
    fig.tight_layout()
    if path=="default":
        plt.savefig(os.path.join(ROOT_DIR, '../../figs/tmp.png'))  
    else:
        plt.savefig(path)  
    plt.close()


def cytotoxicity_curation_with_burst_assays(config, df_all, df, aeids_target_assays):
    """
    Cytotoxicity curation of target assays via burst assays.
    """
    burst_assays_aeids = df[df['burst_assay'] == 1]['aeid']

    target_assays_df = df_all[df_all['aeid'].isin(aeids_target_assays)].reset_index(drop=True)
    non_target_assays_df = df_all[~df_all['aeid'].isin(aeids_target_assays)].reset_index(drop=True)
    burst_assays = df_all[df_all['aeid'].isin(burst_assays_aeids.values)].reset_index(drop=True)

    if not burst_assays.empty:
        # Get the cytotox numbers (mean, mad etc.) for each chemical from the burst assays
        # Some names have changed in the new tcpl version 3.0, e.g. cytotox_median_um = cyto_pt_um
        cytotox_df = compute_cytotoxicity_from_burst_assays(config, burst_assays)

        # Plot if cytotox_df data is complete, eg. if each chemical has a cyto_pt_um
        check_cytotoxicity_completeness(cytotox_df)

        # Plot overview of cytotoxicity data
        # Need to make this fig better
        plot_overview_of_cytotoxicity_data(cytotox_df)

        # Split active and inactive cases in target assays
        is_active = target_assays_df["hitcall"] > 0
        active_cases = target_assays_df[is_active].reset_index(drop=True)
        inactive_cases = target_assays_df[~is_active].reset_index(drop=True)

        print(f"Active cases in target assays: {len(active_cases)}")
        print(f"Inactive cases in target assays: {len(inactive_cases)}")

        # Merge active_cases with cytotox info
        active_cases = active_cases.merge(cytotox_df, on="dsstox_substance_id", how="left")

        # Flag different cases, active_cases["cytotox_ref"] != 'burst', -> already handled by matching viability assays
        rest_to_handle = active_cases["cytotox_ref"] == 'burst'
        active_cases.loc[rest_to_handle] = cytotox_adjustment_for_rest_of_cases_based_on_burst_assays(active_cases.loc[rest_to_handle])

        # Print summary of flags
        flag_counts = active_cases["cytotox_ref"].value_counts(dropna=False)
        print(flag_counts)

        # Count
        count_hitc = pd.DataFrame({'hitcall': ["inactive", "active"], 'count': [(target_assays_df["hitcall"] == 0).sum(), (target_assays_df["hitcall"] > 0).sum()]})
        count_cytotox_ref = active_cases["cytotox_ref"].value_counts().reset_index()
        count_cytotox_ref.columns = ["cytotox_ref", "count"]

        # Plot an overview of the flagging and hit calls
        # plot_overview_cytotoxicity_flagging_and_hitcalls(count_cytotox_ref, count_hitc)

        return active_cases
    else:
        print("No burst assays found: Process burst assays to have cytotoxicity filtering work!")
        return None
    

def compute_cytotoxicity_from_burst_assays(config, burst_assays):
    """
    Compute cytotoxicity from burst assays.
    """
    threshold_cytotox_min_tested = config['threshold_cytotox_min_test']
    # min_test = int(0.8 * len(burst_assays)) if threshold_cytotox_min_tested <= 1 else threshold_cytotox_min_tested
    burst_assays = burst_assays[~burst_assays['best_aic_model'].isin(['gnls', 'gnls2'])]
    hitc_num = config['threshold_cytotox_hitc_num']

    def compute_metrics(x):
        med = np.nanmedian(np.log10(x.loc[x['hitcall'] >= hitc_num, 'acc']))
        mad = get_mad(np.log10(x.loc[x['hitcall'] >= hitc_num, 'acc']))
        ntst = len(x)
        nhit = np.sum(x['hitcall'] >= hitc_num)
        burstpct = nhit / ntst

        result = {"med": med, "mad": mad, "ntst": ntst, "nhit": nhit, "burstpct": burstpct}
        return pd.Series(result, name="metrics")

    burst_assays = burst_assays.groupby(['dsstox_substance_id']).apply(compute_metrics).reset_index()

    burst_assays['used_in_global_mad_calc'] = burst_assays['burstpct'] > 0.05
    gb_mad = np.median(burst_assays[burst_assays['used_in_global_mad_calc']]['mad'])
    burst_assays['global_mad'] = gb_mad
    burst_assays['cyto_pt'] = burst_assays['med']
    burst_assays.loc[burst_assays['burstpct'] < 0.05, 'cyto_pt'] = config['threshold_cytotox_default_pt']
    burst_assays['cyto_pt_um'] = 10 ** burst_assays['cyto_pt']
    burst_assays['lower_bnd_um'] = 10 ** (burst_assays['cyto_pt'] - 3 * gb_mad)
    # burst_assays = burst_assays.drop(columns=['burstpct'])
    # Save the burst assays summary also
    path = os.path.join(METADATA_DIR_PATH, f"cytotox_{FILE_FORMAT}")
    burst_assays.to_parquet(path, compression='gzip')
    path = os.path.join(METADATA_DIR_PATH, f"cytotox_.csv")
    burst_assays.to_csv(path)

    return burst_assays


def check_cytotoxicity_completeness(cytotox):
    missing_vals = cytotox["cyto_pt_um"].isna()
    if missing_vals.sum() == 0:
        print("No incomplete cytotoxicity data")
    else:
        cytotox_incomplete = cytotox[missing_vals]
        print(f"Incomplete cytotoxicity data; nrows={cytotox_incomplete.shape[0]}")
        cytotox.loc[missing_vals, "cyto_pt_um"] = cytotox["cyto_pt_um"].median()


def plot_overview_of_cytotoxicity_data(cytotox):
    """
    Plot overview of cytotoxicity data.
    """
    fig, axes = plt.subplots(5, 1, figsize=(10, 10))
    axes = axes.flatten()
    titles = ["Median (ac50) cytotoxicity (log10 µM) ", "MAD (ac50) cytotoxicity (log10 µM)", "Lower bound: Median - 3 * global MAD (log10 µM)", "# tested", "# active"]
    x_labels = ["cytotox_median_raw", "cytotox_mad", "cytotox_lower_bound", "ntested", "nhit"]
    y_labels = ["Density"] * 5
    x_ranges = [(0, 2), (0, 2), (0, 3), (0, 100), (0, 100)]
    y_ranges = [None, None, None, None, None]
    bins_list = [100, 100, 500, 100, 100]
    legend_notes = ["(all values shown)",
                    "(values > 1 not shown)",
                    "(values > 120 not shown)",
                    "(all values shown)",
                    "(all values shown)"]
    data = [cytotox["cyto_pt"], cytotox["mad"], np.log10(cytotox["lower_bnd_um"]), cytotox["ntst"], cytotox["nhit"]]
    for i, (ax, data, bins, title, x_label, y_label, legend_note, x_range, y_range) in enumerate(
            zip(axes, data, bins_list, titles, x_labels, y_labels, legend_notes, x_ranges, y_ranges)):
        ax.hist(data, bins=bins, color="cornflowerblue")  # label=legend_note
        ax.set_title(title)  # legend_note
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if x_range is not None:
            ax.set_xlim(x_range)
        # if y_range is not None:
        #     ax.set_xlim(y_range)
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT_DIR, '../../figs/cytotox_overview_alldata.png'), dpi=1200)
    plt.close()

def cytotox_adjustment_for_rest_of_cases_based_on_burst_assays(df):
    """
    Cytotoxicity adjustment for rest of cases based on burst assays.
    """
    hitcall_target = df['hitcall']
    acc_target = df['acc']
    acc_cytotox = df['cyto_pt_um']
    mad_cytotox = df['mad']
    nhit_over_ntested = df['burstpct']

    # Estimate probability as the probability that acc_viability < acc_target, where 0 = not cytotox and 1 = cytotoxic
    diff = acc_cytotox - acc_target
    # Variance in the difference is variance of target acc + variance of cytotox acc
    # Convert MAD to stdev, assuming normal dist (https://blog.arkieva.com/relationship-between-mad-standard-deviation/)
    cytotox_sd = (10 ** mad_cytotox) / ((2 / np.pi) ** 0.5)
    # We can estimate acc target from the bootstrap results
    # See fig: bootstrap-single_acc-ac50.pdf for equations to estimate stdev
    sd_target = acc_target * 0.41 + 7 
    var = sd_target ** 2 + cytotox_sd ** 2
    # This gives the probability that diff > 0 based on the cumulative probability distribution with mean = 0 and var = var
    cytotoxicity_confounding_prob = 1 - norm.cdf(diff, loc=0, scale=var ** 0.5)
    # Multiply by nhit_over_ntested
    cytotoxicity_confounding_prob *= nhit_over_ntested
    # cytotoxicity_confounding_prob = "prob that cytotoxicity kicks in at lower concentrations than specific toxicity" *  "ratio where cytotoxicity occurs below the max tested concentration"
    # "new hitcall" = "orignial hitcall" * (1 - cytotoxicity_confounding_prob)
    prob_cytotoxicity_corrective = (1 - cytotoxicity_confounding_prob)
    mask_non_nan = ~np.isnan(prob_cytotoxicity_corrective)
    df.loc[mask_non_nan, 'hitcall_c'] = hitcall_target * prob_cytotoxicity_corrective
    df['cytotox_prob'] = cytotoxicity_confounding_prob
    df['cytotox_acc'] = acc_cytotox

    return df


def ice_curation_adding_omit_flags(aeid, assay_component_info_full, df):
    """
    Add omit flags based on ICE curation.
    """
    # Curve/assay-based curation:
    # For NovaScreen (NVS) cell-free biochemical assays, any active calls with less than 50% efficacy.
    condition_assay = assay_component_info_full['assay_component_endpoint_name'].str.startswith('NVS_') & (
                assay_component_info_full['cell_format'] == 'cell-free')
    if aeid in assay_component_info_full[condition_assay]['aeid'].values:
        condition_omit_flag = df['top'] < 0.5  # NovaScreen (NVS) cell-free biochemical assays normalized as percent_activity
        df.loc[condition_omit_flag, 'omit_flag'] = "OMIT (assay-based)"

    # For NCATS Tox21 assays, any active calls where only the lowest concentration tested exceeded the assay activity cutoff threshold and the best-fit curve was a gain-loss model.
    # Note: NCATS Tox21 assays not found

    # Any down-direction (i.e., inhibition, antagonism, loss-of-signal, etc.) active call where the best-fit curve was a gain-loss model.
    if aeid in assay_component_info_full[assay_component_info_full['signal_direction'] == 'loss']['aeid'].values:
        condition_omit_flag = df['best_aic_model'].isin(
            ['gnls', 'gnls2'])  # gnls and gnls2 both model loss of activity for increasing concentrations
        df.loc[condition_omit_flag, 'omit_flag'] = "OMIT (assay-based)"
    concs = df['conc'].apply(json.loads)

    # Any active call where the best-fit curve was a gain-loss model and AC50 that was extrapolated below the testing concentration range.
    min_concs = list(map(min, concs))
    condition_omit_flag = df['best_aic_model'].isin(['gnls', 'gnls2']) & (df['ac50'] < min_concs)
    df.loc[condition_omit_flag, 'omit_flag'] = "OMIT (assay-based)"

    # Any active concentration-response curve where the AC50 was extrapolated to a concentration above the tested concentration range.
    max_concs = list(map(max, concs))
    condition_omit_flag = df['ac50'] > max_concs
    df.loc[condition_omit_flag, 'omit_flag'] = "OMIT (assay-based)"

    # Any active call with flags 11 and 16 from the tcpl pipeline, which suggest marginal efficacy and likely overfitting.
    # Note: fitc flags 11 and 16 not availbale in the new (py)tcpl v3.0. Map new quality warning flags

    # ICE omits for the cHTS data set entire assay endpoints (already done in pipeline setup by subset aeids):

    # Chemical QC-based curation:
    destination_path = os.path.join(METADATA_DIR_PATH, f"compounds_qc_omit.parquet.gzip")
    compounds_qc_omit_df = pd.read_parquet(destination_path)
    condition_omit_flag = df['dsstox_substance_id'].isin(compounds_qc_omit_df['dsstox_substance_id'])
    df.loc[condition_omit_flag, 'omit_flag'] = "OMIT (chemical-based)"

    return(df["omit_flag"])