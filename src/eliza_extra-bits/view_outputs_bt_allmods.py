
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
    files_bt = glob.glob(os.path.join(ROOT_DIR, '../../data/output/bootstraps_allmods/*'+aeid+'.parquet.gzip'))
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
bt_summary_res.to_csv(os.path.join(ROOT_DIR, '../../data/output/bootstraps_allmods/bt_summary_res_allmods.csv'))
bt_full_res.to_parquet(os.path.join(ROOT_DIR, '../../data/output/bootstraps_allmods/bt_summary_res_allmods.parquet.gzip'), compression='gzip')

# Retrieve results
bt_summary_res = pd.read_csv(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_summary_res.csv')).drop("Unnamed: 0", axis=1)
bt_full_res = pd.read_parquet(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_summary_res.parquet.gzip'))
bt_summary_res_allmods = pd.read_csv(os.path.join(ROOT_DIR, '../../data/output/bootstraps_allmods/bt_summary_res_allmods.csv')).drop("Unnamed: 0", axis=1)
bt_full_res_allmods = pd.read_parquet(os.path.join(ROOT_DIR, '../../data/output/bootstraps_allmods/bt_summary_res_allmods.parquet.gzip'))

#%% Bring together the results

# Merge the true results into the bootstrap results
params = ["aeid","dsstox_substance_id",'best_aic_model','forced_hill','ac50', 'ac95', 'acc', 'confidence_braun', 'hitcall', 'fitc']
for aeid in list(aeid_results):
    df = aeid_results[aeid]
    if df is None:
        continue
    if aeid == aeids_list[0]:
        summary_res = df[params]
    else:
        summary_res = pd.concat([summary_res,df[params]])
bt_summary_res["id"] = [ "_".join([str(a),c]) for a,c in zip(bt_summary_res["aeid"],bt_summary_res["dsstox_substance_id"]) ]
bt_summary_res_allmods["id"] = [ "_".join([str(a),c]) for a,c in zip(bt_summary_res_allmods["aeid"],bt_summary_res_allmods["dsstox_substance_id"]) ]
bt_full_res["id"] = [ "_".join([str(a),c]) for a,c in zip(bt_full_res["aeid"],bt_full_res["dsstox_substance_id"]) ]
bt_full_res_allmods["id"] = [ "_".join([str(a),c]) for a,c in zip(bt_full_res_allmods["aeid"],bt_full_res_allmods["dsstox_substance_id"]) ]
summary_res["id"] = [ "_".join([str(a),c]) if c is not None else np.nan for a,c in zip(summary_res["aeid"],summary_res["dsstox_substance_id"]) ]
full_res_allmods = pd.merge(bt_summary_res_allmods, summary_res.drop(["aeid","dsstox_substance_id"],axis=1), on=["id"])
full_res_allmods["hit_hitcall"] = full_res_allmods["hitcall"] > config['activity_threshold']
# Get the other bootstrap results in the same order
full_res_ids = (full_res_allmods.copy()).drop(full_res_allmods.columns[full_res_allmods.columns!="id"],axis=1)
full_res = pd.merge(full_res_ids, bt_summary_res, on=["id"], how="left")
full_full_res = pd.merge(full_res_ids, bt_full_res, on=["id"], how="left")
full_full_res_allmods = pd.merge(full_res_ids, bt_full_res_allmods, on=["id"], how="left")

print(str(full_res_allmods.shape[0])+" assay-chemical pairs from "+str(len(np.unique(full_res_allmods["aeid"])))+" assays were bootstrapped.")
print("Number of bootstraps per a-c pair, allmods: "+str(np.unique(full_res_allmods["n_bootstraps"])))
n_hits_bt = np.nansum(full_res_allmods["frac_hits_from_all"]*full_res_allmods["n_bootstraps"])
print("Hits from all bootstrap-runs: "+str(n_hits_bt)+" of "+str(sum(full_res_allmods["n_bootstraps"]))+" ("+str(n_hits_bt/sum(full_res_allmods["n_bootstraps"])*100)+"%)")


#%% Look through the results

# Compare the results from the bootstrap set ups
params = ["ac50_mean","ac50_sd","acc_mean","acc_sd",'median_hitcall']
fig, ax = plt.subplots(2,len(params),figsize=(10,5))
for i,p in enumerate(params):
    maxvalue = 75 if p.count("_sd")==1 else 200 # Maximum value to show (remove a few high outliers)
    # Plot 1:1
    ax[0,i].plot(full_res[p][full_res_allmods["hit_hitcall"]],full_res_allmods[p][full_res_allmods["hit_hitcall"]],"bo",alpha=0.2)
    ax[0,i].plot(full_res[p][full_res_allmods["hit_hitcall"]],full_res[p][full_res_allmods["hit_hitcall"]],"r-")
    ax[0,i].set_xlabel("BT-ForcedHill: "+p)
    ax[0,i].set_ylabel("BT-AllMods: "+p)
    # Plot hists and print comparisons
    data = [full_res[p][full_res_allmods["hit_hitcall"]],full_res_allmods[p][full_res_allmods["hit_hitcall"]]]
    for n in np.arange(len(data)):
        data[n][data[n]>maxvalue]=maxvalue
    diff = np.nanmean((data[1]-data[0]))
    pval = ttest_rel(data[1],data[0],nan_policy="omit")[1]
    ax[0,i].set_title(p+": Mean, All - FH ="+str(np.round(diff,3))+" ("+str(np.round(pval,4))+")",fontsize=5)
    ax[1,i].hist(data,bins=50,histtype='step',density=True,label=["forced hill","all models"])
    ax[1,i].set_xlabel(p)
    if i==0:
        ax[1,i].legend(prop={'size': 5})
    if p != 'median_hitcall': # Fix axis lims (some high outliers)
        ax[0,i].set_ylim((0,maxvalue))
        ax[0,i].set_xlim((0,maxvalue))
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/compare_bt_setups.png'))  
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/compare_bt_setups.pdf'))  
plt.close()

# Look at how often each model was chosen, with and without hits
eachmod = list()
for x in full_full_res_allmods['best_aic_model']:
    x = [ "None" if v is None else v for v in x ]
    eachmod = eachmod+x
models = np.unique(eachmod)
eachhit = list()
for x in full_full_res_allmods['hitcall']:
    x = [ "None" if v is None else v for v in x ]
    eachhit = eachhit+x
tmp = np.array(eachhit) > config['activity_threshold']
# Make a bar chart, hits and no hits, counts of models
counts_all = np.array([ eachmod.count(m) for m in models ])
counts_hits = np.array([ list(np.array(eachmod)[tmp]).count(m) for m in models ])
counts = { "all": np.round(counts_all/sum(counts_all),2), "hits": np.round(counts_hits/sum(counts_hits),2) }
x = np.arange(len(models))  # the label locations
width = 0.25  # the width of the bars
multiplier = 0
fig, ax = plt.subplots(layout='constrained')
for attribute, measurement in counts.items():
    offset = width * multiplier
    rects = ax.bar(x + offset, measurement, width, label=attribute)
    ax.bar_label(rects, padding=3, fontsize=6)
    multiplier += 1
ax.set_ylabel('Count') # Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_xticks(x + width, models)
ax.set_ylim(0, 0.4)
ax.legend(loc='upper left', ncols=1)
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/model_counts_allmodsbt.png'))  
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/model_counts_allmodsbt.pdf'))  
plt.close()

# Look at the difference between mean AC50 for forced hill (in bt results) and for each model
eachac50_diff = list()
eachacc_diff = list()
for i, x in enumerate(full_full_res_allmods['ac50']):
    x = [ v - full_res["ac50_mean"].iloc[i] for v in x ] # difference to forced hill results
    eachac50_diff = eachac50_diff+x
eachac50_diff = np.array(eachac50_diff)
for i, x in enumerate(full_full_res_allmods['acc']):
    x = [ v - full_res["acc_mean"].iloc[i] for v in x ] # difference to forced hill results
    eachacc_diff = eachacc_diff+x
eachacc_diff = np.array(eachacc_diff)
eachac50_diff[eachac50_diff>100] = 100 # Restrict values for better view of results
eachac50_diff[eachac50_diff<-50] = -50
eachacc_diff[eachacc_diff>100] = 100
eachacc_diff[eachacc_diff<-50] = -50
# Plot hists
tmp50 = list(); tmpC = list()
for i,m in enumerate(models[1:]):
    r = np.where( (np.array(eachhit) > config['activity_threshold']) & (np.array(eachmod)==m) )[0]
    tmp50.append(list(eachac50_diff[r]))
    tmpC.append(list(eachacc_diff[r]))
fig, ax = plt.subplots(1,2,figsize=(10,5))
labels = [ m+": "+str(round(np.nanmean(v),2)) for m,v in zip(models[1:],tmp50)]
ax[0].hist(tmp50,bins=200,histtype='step',density=True,label=labels)
ax[0].set_xlabel("AC50 difference")
ax[0].set_ylim((0,0.25))
ax[0].legend(prop={'size': 8})
labels = [ m+": "+str(round(np.nanmean(v),2)) for m,v in zip(models[1:],tmpC)]
ax[1].hist(tmpC,bins=200,histtype='step',density=True,label=labels)
ax[1].set_xlabel("ACC difference")
ax[1].set_ylim((0,0.25))
ax[1].legend(prop={'size': 8})
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/model_ACC-AC50-differences.png'))  
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/model_ACC-AC50-differences.pdf'))  
plt.close()