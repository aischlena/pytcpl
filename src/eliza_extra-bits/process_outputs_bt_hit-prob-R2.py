
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors
from datetime import datetime
import glob
from scipy.optimize import curve_fit
from scipy.stats import ttest_rel
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
pd.options.mode.chained_assignment = None  # default='warn'

parent_dir = "/data/eliza/pytcpl/"
sys.path.append(parent_dir)

from src.pipeline.pipeline_constants import ROOT_DIR, AEIDS_LIST_PATH
from src.pipeline.pipeline_helper import load_config,  query_db
AEIDS_LIST_PATH = '/data/eliza/pytcpl/config/bootstrap_aeid_list.in'

config, config_path = load_config()
global CONFIG
CONFIG = config

#%% Get the data

with open(AEIDS_LIST_PATH, 'r') as file:
    aeids_list = [line.strip() for line in file]

aeid_results = dict()
params = ["aeid","dsstox_substance_id","n_bootstraps","n_gnls","n_hill","n_forcedhill","n_validhits","frac_hits_from_valid","frac_hits_from_all","acc_mean","acc_sd","acc_n","ac50_mean","ac50_sd","ac50_n","median_hitcall","median_confidence_braun","median_fitc","flag_av_reps_less_than_2","flag_high_baseline_var","flag_borderline","flag_model_dir","flag_nconcs_less_than_4"]
bt_summary_res = pd.DataFrame(np.zeros((0,len(params)))) # We will add a row here for each chemical-assay pair
bt_summary_res.columns = params
params_full = ["aeid","dsstox_substance_id","hitcall","confidence_braun","fitc","acc","ac50",'best_aic_model'] # params where we save the full bootstrap results as arrays
bt_full_res = pd.DataFrame(np.zeros((0,len(params_full))))
bt_full_res.columns = params_full
for aeid in aeids_list:
    # Get the "true" processed data 
    file = os.path.join(ROOT_DIR, '../../data/output/'+aeid+'.parquet.gzip')
    if not os.path.exists(file):
        print("AEID",aeid,": No file; skipping")
        aeid_results[aeid] = None
        continue
    time_processed = datetime.fromtimestamp(os.path.getmtime(file))
    print("AEID",aeid,": Processed on",time_processed)
    aeid_results[aeid] = pd.read_parquet(file)
    ### Stop here if reading in bt results
    # Read and concatenate the processed data for each bootstrap
    files_bt = glob.glob(os.path.join(ROOT_DIR, '../../data/output/bootstraps_hit-prob-pR2/*'+aeid+'.parquet.gzip'))
    for f in files_bt:
        tmp = pd.read_parquet(f).drop(["resp","conc"],axis=1)
        if f == files_bt[0]:
            bt_res = tmp
        else:
            bt_res = pd.concat([bt_res,tmp])
    # Summarise the bootstrap results for each chemical
    all_chems = bt_res["dsstox_substance_id"]
    all_chems = np.unique([ c for c in all_chems if c is not None ])
    for ch in all_chems:
        tmp = bt_res[bt_res["dsstox_substance_id"]==ch]
        this_res = pd.DataFrame(np.zeros((1,len(params)))) # We will add a row here for each chemical-assay pair
        this_res.columns = params
        this_res["aeid"] = aeid
        this_res["dsstox_substance_id"] = ch
        this_res["n_bootstraps"] = tmp.shape[0]
        this_res["n_gnls"] = sum(tmp['best_aic_model']=="gnls") 
        this_res["n_hill"] = sum(tmp['best_aic_model']=="hill") 
        this_res["n_forcedhill"] = np.nansum(tmp["forced_hill"])
        this_res["acc_mean"] = np.nanmean(tmp["acc"])
        this_res["acc_sd"] = np.nanstd(tmp["acc"])
        this_res["acc_n"] = tmp.shape[0] - sum(np.isnan(tmp["acc"]))
        this_res["ac50_mean"] = np.nanmean(tmp["ac50"])
        this_res["ac50_sd"] = np.nanstd(tmp["ac50"])
        this_res["ac50_n"] = tmp.shape[0] - sum(np.isnan(tmp["ac50"]))
        this_res["median_hitcall"] = np.nanmedian(tmp["hitcall"])
        this_res["median_confidence_braun"] = np.nanmedian(tmp["confidence_braun"])
        this_res["median_fitc"] = np.nanmedian(tmp["fitc"])
        this_res["n_validhits"] = np.nansum(~np.isnan(tmp["hitcall"]))
        this_res["frac_hits_from_valid"] = np.nansum(tmp["hitcall"]>=config['activity_threshold'])/this_res["n_validhits"]
        this_res["frac_hits_from_all"] = np.nansum(tmp["hitcall"]>=config['activity_threshold'])/this_res["n_bootstraps"]
        # Store counts of a few flags as well
        this_res["flag_av_reps_less_than_2"] = np.nansum([ s.count("Average number of replicates per conc is less than 2") for s in tmp["cautionary_flags"] ])
        this_res["flag_high_baseline_var"] = np.nansum([ s.count("Bmd > ac50, indication of high baseline variability") for s in tmp["cautionary_flags"] ])
        this_res["flag_borderline"] = np.nansum([ s.count("Borderline") for s in tmp["cautionary_flags"] ])
        this_res["flag_model_dir"] = np.nansum([ s.count("Model directionality questionable") for s in tmp["cautionary_flags"] ])
        this_res["flag_nconcs_less_than_4"] = np.nansum([ s.count("Number of concentrations tested is less than 4") for s in tmp["cautionary_flags"] ])
        # Save to the df
        bt_summary_res = pd.concat([bt_summary_res,this_res])
        # Collect the "full" results as well
        this_res = pd.DataFrame(np.zeros((1,len(params_full)))) # We will add a row here for each chemical-assay pair
        this_res.columns = params_full
        this_res["aeid"] = aeid
        this_res["dsstox_substance_id"] = ch
        this_res["hitcall"] = [list(tmp["hitcall"])]
        this_res["confidence_braun"] = [list(tmp["confidence_braun"])]
        this_res["fitc"] = [list(tmp["fitc"])]
        this_res["acc"] = [list(tmp["acc"])]
        this_res["ac50"] = [list(tmp["ac50"])]
        this_res['best_aic_model'] = [list(tmp['best_aic_model'])]
        bt_full_res = pd.concat([bt_full_res,this_res])

# Save for faster retrieval
bt_summary_res.to_csv(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_hit-prob-pR2_res.csv'))
bt_full_res.to_parquet(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_hit-prob-pR2_res.parquet.gzip'), compression='gzip')

# Retrieve results
bt_summary_res = pd.read_csv(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_hit-prob-pR2_res.csv')).drop("Unnamed: 0", axis=1)
bt_full_res = pd.read_parquet(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_hit-prob-pR2_res.parquet.gzip'))

# Quick summary
full_res = bt_summary_res.copy()
print(str(full_res.shape[0])+" assay-chemical pairs from "+str(len(np.unique(full_res["aeid"])))+" assays were bootstrapped.")
print("Number of bootstraps per a-c pair: "+str(np.unique(full_res["n_bootstraps"])))
