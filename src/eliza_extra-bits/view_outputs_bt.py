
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

def create_bins(x,y,nbins=20,rmnans=True,func="mean"):
    step = (np.nanmax(x)-np.nanmin(x))/nbins # Set a width to bin the data by first
    xdata = np.arange(np.nanmin(x)+step/2,np.nanmax(x)+step/2,step) # full_res["frac_hits_from_valid"]
    ydata = xdata*np.nan
    ydata_sd = xdata*np.nan
    for n in np.arange(0,len(xdata)): # Bin the data, to account for most points being around 0 or 1
        r = np.abs(x-xdata[n])<=step/2
        if func=="mean":
            ydata[n] = np.nanmean(y[r])
        if func=="median":
            ydata[n] = np.nanmedian(y[r])
        ydata_sd[n] = np.nanstd(y[r])
    if rmnans:
        xdata = xdata[~np.isnan(ydata)]; ydata_sd = ydata_sd[~np.isnan(ydata)]; ydata = ydata[~np.isnan(ydata)]
    return(xdata,ydata,ydata_sd)

def lin(x, a, b):
    y = a*x + b
    return (y)

#%% Get the data

# Aeid list from file
with open(AEIDS_LIST_PATH, 'r') as file:
    aeids_list = [line.strip() for line in file]
# Get actual AEID list from bt runs (sometimes different...?)
files_bt = glob.glob(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt-0_*.parquet.gzip'))
aeids_list = [ n.split("_")[1].split(".")[0] for n in files_bt ]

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
    files_bt = glob.glob(os.path.join(ROOT_DIR, '../../data/output/bootstraps/*'+aeid+'.parquet.gzip'))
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
bt_summary_res.to_csv(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_summary_res.csv'))
bt_full_res.to_parquet(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_summary_res.parquet.gzip'), compression='gzip')

# Retrieve results
bt_summary_res = pd.read_csv(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_summary_res.csv')).drop("Unnamed: 0", axis=1)
bt_full_res = pd.read_parquet(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_summary_res.parquet.gzip'))

#%% Bring together the results

# Merge the true results into the bootstrap results
params = ["aeid","dsstox_substance_id",'best_aic_model','forced_hill','ac50', 'ac95', 'acc', 'confidence_braun', 'hitcall', 'fitc']
i = 0 
for aeid in list(aeid_results):
    df = aeid_results[aeid]
    if df is None:
        continue
    i += 1

    if aeid == aeids_list[0]:
        summary_res = df[params]
    else:
        summary_res = pd.concat([summary_res,df[params]])
bt_summary_res["id"] = [ "_".join([str(a),c]) for a,c in zip(bt_summary_res["aeid"],bt_summary_res["dsstox_substance_id"]) ]
summary_res["id"] = [ "_".join([str(a),c]) if c is not None else np.nan for a,c in zip(summary_res["aeid"],summary_res["dsstox_substance_id"]) ]
full_res = pd.merge(bt_summary_res, summary_res.drop(["aeid","dsstox_substance_id"],axis=1), on=["id"])
full_res["hit_hitcall"] = full_res["hitcall"] > config['activity_threshold']

# Add the pseudo R2
full_res = full_res.rename(columns={'confidence_braun': "pR2_coxsnell"}) # single-fit pR2
bt_pR2 = pd.read_csv(os.path.join(ROOT_DIR, '../../data/output/bootstraps/bt_hit-prob-pR2_res.csv')).drop("Unnamed: 0", axis=1)
bt_pR2["id"] = [ "_".join([str(a),c]) for a,c in zip(bt_pR2["aeid"],bt_pR2["dsstox_substance_id"]) ]
bt_pR2 = bt_pR2[["id",'median_confidence_braun']]
bt_pR2 = bt_pR2.rename(columns={'median_confidence_braun': "median_pR2_coxsnell"}) # single-fit pR2
full_res = pd.merge(full_res, bt_pR2, on=["id"])
full_res["pR2_coxsnell"][full_res["pR2_coxsnell"]>1] = 1
full_res["hitcall_pR2"] = full_res["hitcall"]*full_res["pR2_coxsnell"]
full_res["median_hitcall_pR2"] = full_res["median_hitcall"]*full_res["median_pR2_coxsnell"]
full_res["hit_hitcall_pR2"] = full_res["hitcall_pR2"] > config['activity_threshold']

print(str(full_res.shape[0])+" assay-chemical pairs from "+str(len(np.unique(full_res["aeid"])))+" assays were bootstrapped.")
print("Number of bootstraps per a-c pair: "+str(np.unique(full_res["n_bootstraps"])))
print("Hits from the single-runs: "+str(sum(full_res["hit_hitcall"]))+" of "+str(full_res.shape[0])+" ("+str(sum(full_res["hit_hitcall"])/full_res.shape[0]*100)+"%)")
n_hits_bt = np.nansum(full_res["frac_hits_from_all"]*full_res["n_bootstraps"])
print("Hits from all bootstrap-runs: "+str(n_hits_bt)+" of "+str(sum(full_res["n_bootstraps"]))+" ("+str(n_hits_bt/sum(full_res["n_bootstraps"])*100)+"%)")
n_valid = np.nansum(full_res["n_validhits"])
n_hits_bt_valid = np.nansum(full_res["frac_hits_from_valid"]*full_res["n_validhits"])
print("Hits from valid bootstrap-runs: "+str(n_hits_bt_valid)+" of "+str(n_valid)+" ("+str(n_hits_bt_valid/n_valid*100)+"%)")

#%% Look through the results

# Plot the true and Braun hitcall against the bootstrap hitcall results
fig, ax = plt.subplots(2,4,figsize=(10,6))
x = ["frac_hits_from_valid","frac_hits_from_all",'median_hitcall','median_pR2_coxsnell'] # Params from bootstrap
y = ["hitcall","pR2_coxsnell"]
for i, pi in enumerate(x):
    for j, pj in enumerate(y):
        xdata,ydata,ydata_sd = create_bins(full_res[pi],full_res[pj])
        ax[j,i].plot(full_res[pi],full_res[pj],"co",alpha=0.1)
        ax[j,i].plot(xdata,ydata,"bo")
        ax[j,i].plot(xdata,xdata,"r-")
        ax[j,i].set_xlabel(pi)
        ax[j,i].set_ylabel(pj)
        ax[j,i].set_ylim(-0.05,1.05)
        ax[j,i].set_xlim(-0.05,1.05)
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/correlations_with_hits.png'))  
plt.close()

# Linear fit between the hitcall confidence and the median hitcall / actual proportion of hits (using confidence set in configs)
fig, ax = plt.subplots(1,2,figsize=(8,5))
for i,p in enumerate(["frac_hits_from_valid","median_hitcall"]):
    xdata,ydata,ydata_sd = create_bins(full_res[p],full_res["hitcall"])
    p0 = [1,1] # this is an mandatory initial guess
    popt, pcov = curve_fit(lin, xdata, ydata, p0, method='lm')
    ypred = lin(xdata,*popt)
    ax[i].plot(full_res[p],full_res["hitcall"],"c.",alpha=0.1)
    ax[i].plot(xdata,ydata,"bo")
    ax[i].plot(xdata,ydata-ydata_sd,"b:", linewidth=0.5)
    ax[i].plot(xdata,ydata+ydata_sd,"b:", linewidth=0.5)
    ax[i].plot(xdata,ypred,"r-", linewidth=1.5,label="y = "+str(round(popt[0],2))+" * x + "+str(round(popt[1],2)))
    ax[i].plot(xdata,xdata,"r:", linewidth=0.5)
    if p == "frac_hits_from_valid":
        ax[i].set_xlabel("Fraction of hits in bootstrap")
    else: 
        ax[i].set_xlabel("Median hitcall in bootstrap")
    ax[i].set_ylabel("Assigned hitcall")
    ax[i].legend()
    pval = ttest_rel(full_res[p],full_res["hitcall"],nan_policy="omit")[1]
    print(p+": "+str(pval))
    pval = ttest_rel(xdata,ydata,nan_policy="omit")[1]
    print(p+", binned: "+str(pval))
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/hitcall_transformation.png'))  
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/hitcall_transformation.pdf'))  
plt.close()

# Linear fit between the hitcall confidence w pR2 and the median hitcall / actual proportion of hits (using confidence set in configs)
fig, ax = plt.subplots(1,2,figsize=(8,5))
for i,p in enumerate(["frac_hits_from_valid","median_hitcall"]):
    xdata,ydata,ydata_sd = create_bins(full_res[p],full_res["hitcall_pR2"])
    p0 = [1,1] # this is an mandatory initial guess
    popt, pcov = curve_fit(lin, xdata, ydata, p0, method='lm')
    ypred = lin(xdata,*popt)
    ax[i].plot(full_res[p],full_res["hitcall_pR2"],"c.",alpha=0.1)
    ax[i].plot(xdata,ydata,"bo")
    ax[i].plot(xdata,ydata-ydata_sd,"b:", linewidth=0.5)
    ax[i].plot(xdata,ydata+ydata_sd,"b:", linewidth=0.5)
    ax[i].plot(xdata,ypred,"r-", linewidth=1.5,label="y = "+str(round(popt[0],2))+" * x + "+str(round(popt[1],2)))
    ax[i].plot(xdata,xdata,"r:", linewidth=0.5)
    if p == "frac_hits_from_valid":
        ax[i].set_xlabel("Fraction of hits in bootstrap")
    else: 
        ax[i].set_xlabel("Median hitcall in bootstrap")
    ax[i].set_ylabel("Assigned hitcall")
    ax[i].legend()
    pval = ttest_rel(full_res[p],full_res["hitcall"],nan_policy="omit")[1]
    print(p+": "+str(pval))
    pval = ttest_rel(xdata,ydata,nan_policy="omit")[1]
    print(p+", binned: "+str(pval))
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/hitcall_transformation_pR2.png'))  
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/hitcall_transformation_pR2.pdf'))  
plt.close()
# Conclusion:
# pR2 reduces the hitcalls, as the maximum is less than 1, and nearly all values are quite a bit less than 1
np.nanmedian(full_res["pR2_coxsnell"]) # 0.12
np.nanmean(full_res["pR2_coxsnell"]) # 0.31 
# However, the pR2 bears no real relationship to the error reduction of the fit or the "odds ratio" due to the heteroscedascity of the data
# Therefore it is hard to justify this as a probabilistic term in the hit call
# For now, we will use the tcpl hit call probability as it is at least traceable and reproducible

# As above, but points coloured by fit category
colourby = ['fitc','flag_av_reps_less_than_2', 'flag_high_baseline_var',
       'flag_borderline', 'flag_model_dir', 'flag_nconcs_less_than_4',"forced_hill"]
for pc in colourby:
    fig, ax = plt.subplots(1,2,figsize=(8,5))
    for i,p in enumerate(["frac_hits_from_valid","median_hitcall"]):
        pcm = ax[i].scatter(full_res[p],full_res["hitcall"], s=100, c=full_res[pc],cmap="rainbow")
        xdata,ydata,ydata_sd = create_bins(full_res[p],full_res["hitcall"])
        ax[i].plot(xdata,ydata,"kx")
        ax[i].plot(xdata,xdata,"r:", linewidth=0.5)
        if p == "frac_hits_from_valid":
            ax[i].set_xlabel("Fraction of hits in bootstrap")
        else: 
            ax[i].set_xlabel("Median hitcall in bootstrap")
        fig.colorbar(pcm, ax=ax[i])
        ax[i].set_ylabel("Assigned hitcall")
        ax[i].legend()
    fig.tight_layout()
    plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/hitcall_colour-by-'+pc+'.png'))  
    plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/hitcall_colour-by-'+pc+'.pdf'))  
    plt.close()

# Hist of single hitcalls and bootstrap results
data = [full_res["hitcall"]*100,full_res["median_hitcall"]*100,full_res["frac_hits_from_valid"]*100]
fig, ax = plt.subplots(1,1)
ax.hist(data,bins=100,histtype='step',density=True,cumulative=True,label=["hitcall","median_hitcall","frac_hits_from_valid"])
ax.set_ylim((0.7,1))
ax.legend(prop={'size': 5})
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/histograms_hits-bt.png'))  
plt.close()

# Plot a histogram of key bootstrap results for hit/not hit
split = ["hit_hitcall","hit_braun"]
param = ["frac_hits_from_valid",'median_hitcall','median_confidence_braun']
fig, ax = plt.subplots(2,3)
for i, s in enumerate(split):
    for j, p in enumerate(param):
        data = [100*full_res[p][full_res[s]],100*full_res[p][~full_res[s]]]
        ax[i,j].hist(data,bins=20,histtype='step',density=True)
        ax[i,j].set_xlabel(p)
        if j==1: ax[i,j].set_title(s+": n_hits = "+str(sum(full_res[s])))
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/histograms_hits_nohits.png'))  
plt.close()

# How does the fitc relate?
# Also look through the Watt paper and create analogous figures where possible...

#%% How can we estimate uncertainty in ACC/AC50 based on only eg. bmad and hitcall confidence?

full_res_cut = full_res.copy()
full_res_cut['ac50_mean'][full_res['ac50_mean']>200] = np.nan
full_res_cut['ac50'][full_res['ac50']>200] = np.nan
print(str(sum(full_res['ac50_mean']>200))+" of "+str(len(full_res['ac50_mean']))+" AC50s cut")
full_res_cut['acc_mean'][full_res['acc_mean']>200] = np.nan
full_res_cut['acc'][full_res['acc']>200] = np.nan
print(str(sum(full_res['acc_mean']>200))+" of "+str(len(full_res['acc_mean']))+" ACCs cut")

print("Mean AC50: "+str(round(np.nanmean(full_res_cut['ac50_mean'][full_res["hit_hitcall"]]),2)))
print("Mean AC50 standard dev: "+str(round(np.nanmean(full_res_cut['ac50_sd'][full_res["hit_hitcall"]]),2)))
print("Median AC50 standard dev: "+str(round(np.nanmedian(full_res_cut['ac50_sd'][full_res["hit_hitcall"]]),2)))
print("Mean ACC: "+str(round(np.nanmean(full_res_cut['acc_mean'][full_res["hit_hitcall"]]),2)))
print("Mean ACC standard dev: "+str(round(np.nanmean(full_res_cut['acc_sd'][full_res["hit_hitcall"]]),2)))
print("Median ACC standard dev: "+str(round(np.nanmedian(full_res_cut['acc_sd'][full_res["hit_hitcall"]]),2)))

# How do mean and estimated ac50 and acc relate?
fig, ax = plt.subplots(3,2,figsize=(8,8))
for i,p in enumerate(["ac50","acc"]):
    xdata,ydata,ydata_sd = create_bins(full_res_cut[p],full_res_cut[p+"_mean"])
    p0 = [1,1] # this is an mandatory initial guess
    popt, pcov = curve_fit(lin, xdata, ydata, p0, method='lm')
    ypred = lin(xdata,*popt)
    ax[0,i].plot(full_res_cut[p],full_res_cut[p+"_mean"],"c.",alpha=0.1)
    ax[0,i].plot(xdata,ydata,"bo")
    ax[0,i].plot(xdata,ydata-ydata_sd,"b:", linewidth=0.5)
    ax[0,i].plot(xdata,ydata+ydata_sd,"b:", linewidth=0.5)
    ax[0,i].plot(xdata,ypred,"r-", linewidth=1.5,label="y = "+str(round(popt[0],2))+" * x + "+str(round(popt[1],2)))
    ax[0,i].plot(xdata,xdata,"r:", linewidth=0.5)
    ax[0,i].set_xlabel(p+" from single fit")
    ax[0,i].set_ylabel("Mean "+p+" across bootstraps")
    ax[0,i].legend()
    # Plot residuals also
    mean_diff = np.nanmean(np.abs(full_res_cut[p]-full_res_cut[p+"_mean"]))
    ax[1,i].plot(full_res_cut[p],full_res_cut[p]-full_res[p+"_mean"],"c.",alpha=0.1,label = "Mean diff. = "+str(round(mean_diff,2)))
    xdata,ydata,ydata_sd = create_bins(full_res_cut[p],full_res_cut[p]-full_res_cut[p+"_mean"])
    ax[1,i].plot(xdata,ydata,"bo")
    ax[1,i].plot(xdata,ydata-ydata_sd,"b:", linewidth=0.5)
    ax[1,i].plot(xdata,ydata+ydata_sd,"b:", linewidth=0.5)
    ax[1,i].plot(xdata,xdata*0,"r:", linewidth=0.5)
    ax[1,i].set_xlabel(p+" from single fit")
    ax[1,i].set_ylabel(p+"_single - "+p+"_bt")
    ax[1,i].legend()
    # And the standard deviation in AC50 and ACSD from the bootstraps
    xdata,ydata,ydata_sd = create_bins(full_res_cut[p],full_res_cut[p+"_sd"])
    p0 = [1,1] # this is an mandatory initial guess
    popt, pcov = curve_fit(lin, xdata, ydata, p0, method='lm')
    ypred = lin(xdata,*popt)
    if p=="acc":
        popt, pcov = curve_fit(lin, xdata[xdata<100], ydata[xdata<100], p0, method='lm')
        ypred = lin(xdata,*popt)
    ax[2,i].plot(full_res_cut[p],full_res_cut[p+"_sd"],"c.",alpha=0.1)
    ax[2,i].plot(xdata,ydata,"bo")
    ax[2,i].plot(xdata,ydata-ydata_sd,"b:", linewidth=0.5)
    ax[2,i].plot(xdata,ydata+ydata_sd,"b:", linewidth=0.5)
    ax[2,i].plot(xdata,ypred,"r-", linewidth=1.5,label="y = "+str(round(popt[0],2))+" * x + "+str(round(popt[1],2)))
    ax[2,i].plot(xdata,xdata,"r:", linewidth=0.5)
    ax[2,i].set_xlabel(p+" from single fit")
    ax[2,i].set_ylabel("Stdev "+p+" across bootstraps")
    ax[2,i].legend()
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/bootstrap-single_acc-ac50.png'))  
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/bootstrap-single_acc-ac50.pdf'))  
plt.close()

# Get the cutoffs
cutoffs = dict()
for aeid in aeids_list:
    # Get the cutoffs for each assay eg. bmad
    file = os.path.join(ROOT_DIR, '../../data/cutoff/'+aeid+'.parquet.gzip')
    if not os.path.exists(file):
        print("AEID",aeid,": No cutoff file; skipping")
        cutoffs[aeid] = None
        continue
    cutoffs[aeid] = pd.read_parquet(file)
    if cutoffs[aeid] is None:
        continue
    if aeid == aeids_list[0]:
        summary_cutoffs = cutoffs[aeid]
    else:
        summary_cutoffs = pd.concat([summary_cutoffs,cutoffs[aeid]])
full_res_c = full_res_cut.copy()
full_res_c["aeid"] = [ int(x) for x in full_res["aeid"]]
full_res_c = pd.merge(full_res_c, summary_cutoffs, on=["aeid"])
full_res_c["bmad"][np.abs(full_res_c["bmad"])>0.5]=0.5 # Set a max for these because of outliers
full_res_c["bmed"][np.abs(full_res_c["bmed"])>0.5]=0.5
full_res_c["onesd"][np.abs(full_res_c["onesd"])>1]=1

# Look at relationships between uncertainty in acc, ac50 etc. and various single-fit data (only for hits)
fig, ax = plt.subplots(2,4,figsize=(10,6))
x = ['fitc','bmad','bmed','onesd'] 
y = ['acc_sd','ac50_sd'] # Params from bootstrap
for i, pi in enumerate(x):
    for j, pj in enumerate(y):
        xdata,ydata,ydata_sd = create_bins(full_res_c[pi][full_res["hit_hitcall"]],full_res_c[pj][full_res["hit_hitcall"]],func="median")
        ax[j,i].plot(full_res_c[pi][full_res["hit_hitcall"]],full_res_c[pj][full_res["hit_hitcall"]],"co",alpha=0.1)
        ax[j,i].plot(xdata,ydata,"bo")
        ax[j,i].set_xlabel(pi)
        ax[j,i].set_ylabel(pj)
        ax[j,i].set_ylim((-5,50))
fig.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/bootstrap/correlations_with_ac50sd.png'))  
plt.close()
# TO DO: Find a relationship here that can be used to estimate ACC_SD to use in cytotox filtering

#%% Create an output file as input for ML
### STILL TO DO!

# Rows = Chemicals
# Columns = Continuous hit calls for AEIDs
# Extra columns...? Flags?

def check_unique(x):
    res = len(x)-len(np.unique(x))
    return(res)

assay_component_endpoint = query_db(f"SELECT * FROM assay_component_endpoint;") # lists 1499 assays (unique aeid)
all_assays = assay_component_endpoint["aeid"]
print(check_unique(all_assays),"duplicates in assays")
chemicals = query_db(f"SELECT * FROM chemical;") # 9559 unique dsstox substance ids
all_chemicals = chemicals['dsstox_substance_id']
print(check_unique(all_chemicals),"duplicates in chemicals")

toxFP_results = np.zeros((chemicals.shape[0],assay_component_endpoint.shape[0]))*np.nan 
toxFP_results = pd.DataFrame(toxFP_results, columns = all_assays, index=all_chemicals)
# rows = chemicals, cols = assays, 0 = not tested, 1 = tested
for aeid in aeids_list:
    print(aeid)
    if aeid_results[aeid] is None:
        continue
    df = aeid_results[aeid]
    for chem in df['dsstox_substance_id']:
        toxFP_results[int(aeid)].loc[chem] = df['hitcall'][df['dsstox_substance_id']==chem]
date = str(datetime.today()).split()[0]
toxFP_results.to_csv(os.path.join(ROOT_DIR, '../../data/output/toxFPs_'+date+'.csv'))

# Add different types of nan, eg. pair not tested, inconclusive results, assay data not processed
# What about dtxsids that have more than one hit call?