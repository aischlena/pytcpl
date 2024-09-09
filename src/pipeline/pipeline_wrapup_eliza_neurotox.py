
import os
import sys
import time
import numpy as np
import pandas as pd
import seaborn as sns
import json
from scipy.stats import norm
pd.options.mode.chained_assignment = None

import matplotlib.pyplot as plt

plt.style.use('ggplot')

parent_dir = os.path.abspath(os.path.join("/data/eliza/pytcpl/src/pipeline", "../.."))
# parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(parent_dir)

from src.pipeline.pipeline_constants import ROOT_DIR, METADATA_SUBSET_DIR_PATH, OUTPUT_DIR_PATH, FILE_FORMAT
from src.pipeline.pipeline_helper import load_config, query_db
from src.pipeline.pipeline_wrapup_eliza_helper import plot_tmp_pie, cytotoxicity_curation_with_burst_assays, ice_curation_adding_omit_flags
#from src.pipeline.pipeline_wrapup_helper import ice_curation_and_cytotoxicity_handling, \
#    save_merged, groupb_by_compounds, group_by_aeids

config, config_path = load_config()
global CONFIG
CONFIG = config

#%% Overall filtering of aeids

assay_component_info_full = pd.read_csv(os.path.join(ROOT_DIR, '../../figs/aeids_overview_selection/assays_info_full.csv')).drop("Unnamed: 0",axis=1) 
# lists the full 1499 assays (unique aeid); comes from aeids_overview_selection
# Has info such as number of chemicals, and cell-based, merged in
assay_component_info_full["fate"] = "NA" # Create space to record the "fate" of each assay

# Get the neurotox aeids
neurotox_aeids = "/data/eliza/pytcpl/config/aeid_list_neurotox.in"
with open(neurotox_aeids, 'r') as file:
    aeids_list_nt = [line.strip() for line in file]

# Add a neurotox column to the info
assay_component_info_full["neurotox"] = 0
for aeid in aeids_list_nt:
    assay_component_info_full.loc[assay_component_info_full["aeid"]==int(aeid),"neurotox"]=1

# Filter for cell-based (these were blocked out initially and not processed)
filter = assay_component_info_full["assay_format_type"] != "cell-based"
assay_component_info_full["fate"][filter] = "Not cell-based"
plot_tmp_pie("fate",assay_component_info_full)

# Cross check assay format type sub
np.unique(assay_component_info_full["assay_format_type_sub"])
np.unique(assay_component_info_full["assay_format_type_sub"][assay_component_info_full["assay_format_type"] == "cell-based"])
np.unique(assay_component_info_full["assay_format_type_sub"][assay_component_info_full["assay_format_type"] != "cell-based"])
# Note: "cell based" arrays break down into 'cell-based format', 'physicochemical format','protein complex format'
# Non-cell-based break down into 'biochemical format', 'cell-free format', 'protein single format'

# Cross check cell_format
np.unique(assay_component_info_full["cell_format"])
np.unique(assay_component_info_full["cell_format"][assay_component_info_full["assay_format_type"] == "cell-based"])
np.unique(assay_component_info_full["cell_format"][assay_component_info_full["assay_format_type"] != "cell-based"])
# Note: "cell based" arrays break down into 'cell line', 'cell-based', 'primary cell', 'primary cell co-culture', 'secondary cell', 'whole embryo'
# Non-cell-based break down into 'cell-free', 'tissue-based cell-free'

# Check which have been processed at all (should only be not-cell-based)
for n, aeid in enumerate(assay_component_info_full["aeid"]):
    file = parent_dir+"/data/output/"+str(aeid)+'.parquet.gzip'
    if not os.path.exists(file):
        if assay_component_info_full["fate"].iloc[n] == "NA":
            assay_component_info_full["fate"].iloc[n] = "Not processed"
        else:
            assay_component_info_full["fate"].iloc[n] = assay_component_info_full["fate"].iloc[n]+"; "+"Not processed"
plot_tmp_pie("fate",assay_component_info_full)

# Find list of neurotox aeids, cell-based, and in invitroDB4.1
missing_aeids = set(aeids_list_nt).difference([str(a) for a in assay_component_info_full.loc[assay_component_info_full["neurotox"]==1,"aeid"]])
tmp = [ f.count("Not cell-based")==1 for f in assay_component_info_full.loc[assay_component_info_full["neurotox"]==1,"fate"] ]
aeids_notcellbased = assay_component_info_full.loc[assay_component_info_full["neurotox"]==1,"aeid"].values[tmp]
tmp = [ f.count("Not cell-based")==0 for f in assay_component_info_full.loc[assay_component_info_full["neurotox"]==1,"fate"] ]
aeids_list_nt_sel = assay_component_info_full.loc[assay_component_info_full["neurotox"]==1,"aeid"].values[tmp]
print(str(len(aeids_list_nt_sel))+" neurotox assays were processed and are not cell-based")

#%% Filtering for each aeid-chemical pair...

# aeid_list = list(assay_component_info_full["aeid"][assay_component_info_full["fate"]=="NA"]) # "target" assays
aeid_list = aeids_list_nt_sel
# aeid_list_long = list(assay_component_info_full["aeid"][(assay_component_info_full["fate"]=="NA") | (assay_component_info_full["burst_assay"] == 1)]) # "target" assays + burst
aeid_list_long = aeid_list+list(assay_component_info_full["aeid"][ assay_component_info_full["burst_assay"] == 1 ]) # "target" assays + burst

# Add column of ICE

# 1. Cytotox based on matching assays where possible

# Get the cytotoxicity counterparts
json_file_path = os.path.join(METADATA_SUBSET_DIR_PATH, "viability_counterparts_aeid.json")
with open(json_file_path, 'r') as json_file:
    viability_counterparts_aeid = json.load(json_file)
tmp = list(viability_counterparts_aeid.keys())
tmp2 = [ viability_counterparts_aeid[v] for v in tmp ]
viability_counterparts = pd.DataFrame({"aeid": tmp, "aeid_viability_counterpart": tmp2})
# Check none of the cytotox counterparts are in the aeid list...
tmp = set(aeid_list).intersection(tmp2)
if len(tmp)>0:
    print(str(len(tmp))+" assays are in both aeid list and viability counterpart list!")

dfs={}
for aeid in aeid_list_long:
    print(aeid)
    file = os.path.join(OUTPUT_DIR_PATH, f"{aeid}{FILE_FORMAT}")
    if not os.path.exists(file):
        if sum([aeid==a for a in aeid_list]): 
            print("No data for neurotox aeid "+aeid)
        continue
    df = pd.read_parquet(file)
    # Add columns (will overwrite previous post-processing if needed)
    df.loc[:, 'viability_aeid'] = np.nan
    df.loc[:, 'cytotox_ref'] = 'burst'
    df.loc[:, 'cytotox_prob'] = np.nan
    df.loc[:, 'cytotox_acc'] = np.nan
    df.loc[:, 'hitcall_c'] = df["hitcall"]

    if sum([aeid==a for a in aeid_list]): # Only carry out cytotox on target assays
        match = viability_counterparts["aeid"]==str(aeid)
        if sum(match)==1:
            viability_assay_endpoint_aeid = np.array(viability_counterparts["aeid_viability_counterpart"][match])[0]
            viability_assay_endpoint_path = os.path.join(OUTPUT_DIR_PATH, f"{viability_assay_endpoint_aeid}{FILE_FORMAT}")
            viability_assay_endpoint = pd.read_parquet(viability_assay_endpoint_path)
            df.loc[:, 'viability_aeid'] = viability_assay_endpoint_aeid
            for i in np.arange(df.shape[0]):
                compound = df['dsstox_substance_id'].iloc[i]
                acc_target = df['acc'].iloc[i]
                hitcall_target = df['hitcall'].iloc[i]
                if hitcall_target == 0: # No cytotox processing if no hit
                    df['cytotox_ref'].iloc[i] = 'not calculated, no hit'
                    df['hitcall_c'].iloc[i] = hitcall_target
                    continue
                # Find the corresponding compounds in viability_assay_endpoint
                matching_row = viability_assay_endpoint[viability_assay_endpoint['dsstox_substance_id'] == compound]
                # Calculate cytotox prob if possible
                if matching_row.empty:
                    # We will need to apply burst filtering here
                    continue
                if not matching_row.empty:
                    # Estimate probability as the probability that acc_viability < acc_target, where 0 = not cytotox and 1 = cytotoxic
                    acc_viability = matching_row['acc'].iloc[0]
                    hitcall_viability = matching_row['hitcall'].iloc[0]
                    diff = acc_viability - acc_target
                    if not np.isnan(diff): # Check if not NaN (if acc not defined -> no cytotoxicity interference reevaluation required)
                        # Variance in the difference is variance of target acc + variance of cytotox acc
                        # If we don't know variance of acc we could use 0.3 as a generous estimate based on Watt and Judson 2018
                        var = (10 ** 0.3) ** 2 + (10 ** 0.3) ** 2
                        # But we can estimate from the bootstrap results
                        # See fig: bootstrap-single_acc-ac50.pdf for equations to estimate stdev
                        var_viability = ( acc_viability * 0.41 + 7 )**0.5
                        var_target = ( acc_target * 0.41 + 7 )**0.5
                        var = (var_viability) ** 2 + (var_target) ** 2

                        # This gives the probability that diff < 0, based on the cumulative probability distribution with mean = 0 and var = var
                        # Diff > 0 means acc_tgt > acc_via, that is, less chance of cytotoxicity
                        # Diff < 0 is evidence of cytotoxicity
                        cytotoxicity_confounding_prob = 1 - norm.cdf(diff, loc=0, scale=var ** 0.5)

                        is_monotonic = df['best_aic_model'].iloc[i] not in ['gnls', 'gnls2']
                        cytotoxicity_confounding_prob *= hitcall_viability * is_monotonic
                        prob_tgt_effect = (1 - cytotoxicity_confounding_prob)

                        df['hitcall_c'].iloc[i] = hitcall_target * prob_tgt_effect
                        df['cytotox_prob'].iloc[i] = cytotoxicity_confounding_prob
                        df['cytotox_acc'].iloc[i] = acc_viability.astype(float)
                        df['cytotox_ref'].iloc[i] = "viability"
    dfs[aeid] = df
df_all = pd.concat(dfs.values(), axis=0)

# 2. Cytotox based on burst assays otherwise
active_cases = cytotoxicity_curation_with_burst_assays(config=config, df_all=df_all, df=assay_component_info_full, aeids_target_assays=aeid_list)
# This returns only the cases that were processed, eg. not done with viability matching, in target assay list, etc.
for n in np.arange(active_cases.shape[0]):
    if n%100==0: print(n)
    if np.isnan(active_cases['cytotox_prob'].iloc[i]):
        continue
    r = np.where( (df_all["aeid"]==active_cases["aeid"].iloc[n]) & (df_all['dsstox_substance_id']==active_cases['dsstox_substance_id'].iloc[n]) )[0]
    df_all['hitcall_c'].iloc[r] = active_cases['hitcall_c'].iloc[i] 
    df_all['cytotox_prob'].iloc[r] = active_cases['cytotox_prob'].iloc[i] 
    df_all['cytotox_acc'].iloc[r] = active_cases['cytotox_acc'].iloc[i] 
    df_all['cytotox_ref'].iloc[r] = "burst"

# 3. ICE filtering and curation - add "omit flag" column
df_all['omit_flag'] = "None"
for aeid in np.unique(df_all["aeid"]):
    print(aeid)
    df = df_all[df_all["aeid"] == int(aeid)]
    print(df.shape)
    df_all['omit_flag'][df_all["aeid"] == aeid] = ice_curation_adding_omit_flags(aeid, assay_component_info_full, df)

#%% Separate back for each aeid and save the results
    
assay_component_info_final = assay_component_info_full.copy()
assay_component_info_final["n_valid_hitcall_c"] = np.nan
assay_component_info_final["n_hitcall_c_hit"] = np.nan
assay_component_info_final["n_hitcall_c_nohit"] = np.nan

for aeid in np.unique(df_all["aeid"]):
    # Get the info for this assay
    r = np.where(assay_component_info_full["aeid"]==aeid)[0]
    if assay_component_info_full["neurotox"].iloc[r].values==0:
        continue
    current_fate = assay_component_info_full["fate"].iloc[r].values
    if current_fate != "NA":
        continue
    df = df_all[df_all["aeid"] == int(aeid)]
    # Find the summary stats
    assay_component_info_final["n_valid_hitcall_c"].iloc[r] = df.shape[0] - sum(df["hitcall_c"].isna())
    assay_component_info_final["n_hitcall_c_hit"].iloc[r] = sum(df["hitcall_c"] > config['activity_threshold']) 
    assay_component_info_final["n_hitcall_c_nohit"].iloc[r] = sum(df["hitcall_c"] < config['activity_threshold']) 
    # Save if valid
    file = os.path.join(OUTPUT_DIR_PATH+"_neurotox", f"{aeid}{FILE_FORMAT}")
    df.to_parquet(file,compression="gzip")
    print("Saving "+file)

# Save also the overview
assay_component_info_final["fate"][(assay_component_info_final["fate"]=="NA") & (assay_component_info_full["neurotox"]==1)] = "Selected assays, neurotox"
assay_component_info_final.to_csv(OUTPUT_DIR_PATH+"_neurotox/"+"assay_overview_all.csv")
selected = assay_component_info_final[assay_component_info_final["fate"]=="Selected assays, neurotox"]
selected.to_csv(OUTPUT_DIR_PATH+"_neurotox/"+"selected.csv")

# Check the number of parquet files in the output dir is right
outputfiles = [ f for f in os.listdir(OUTPUT_DIR_PATH+"_neurotox/") if f.count("parquet")==1 ]