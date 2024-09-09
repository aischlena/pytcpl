
import sys
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import t, chi2
from tqdm import tqdm
import time
import warnings
import traceback
import matplotlib.pyplot as plt 
from scipy.interpolate import UnivariateSpline
pd.options.mode.chained_assignment = None  # default='warn'

parent_dir = os.path.abspath(os.path.join("/data/eliza/pytcpl/src/pipeline", "../.."))
sys.path.append(parent_dir)

from src.pipeline.pipeline_constants import custom_format, ROOT_DIR, PROFILER_PATH, LOG_DIR_PATH, OUTPUT_DIR_PATH, FILE_FORMAT
from src.pipeline.models.models import get_model
from src.pipeline.models.objective_function import get_negative_log_likelihood
from src.pipeline.pipeline_helper import load_config, prolog, launch, launch_script, fetch_raw_data, bye, write_output, epilog, get_msg_with_elapsed_time, get_cutoff, init_aeid, load_method
from src.pipeline.pipeline_methods import mc6_mthds
from src.pipeline.models.track_fitted_params import track_fitted_params

# Select the aeid and the chemical
config, config_path = load_config()
instance_id, instances_total, aeid_list, logger = launch_script(config, config_path)
# aeid = "753" # Set a specific aeid, or an int to take the aeid with that index
aeid = "2363" # For outliers!
if isinstance(aeid,int):
    aeid = aeid_list[aeid]
assay_endpoint_info = prolog(aeid, instance_id)
df = fetch_raw_data()

# Set a specific spid, or an int to take the spid with that index
file = os.path.join(OUTPUT_DIR_PATH+"_final", f"{aeid}{FILE_FORMAT}") # Get also the summary of the fitting to help select an spid
aeid_overview = pd.read_parquet(file)
# aeid_overview[["spid","hitcall","forced_hill"]][(aeid_overview["forced_hill"]==1) & (aeid_overview["hitcall"]>0.95)] # ... to view and select
#spid = "TP0000820D02" # for aeid 753, forced hill, hit (also good "TP0000823C03")
# aeid_overview[["spid","hitcall","forced_hill"]][(aeid_overview["forced_hill"]==0) & (aeid_overview["hitcall"]>0.95)] # ... to view and select
#spid = "TP0000766F05" # hill not forced, hit, no outliers
#spid = "TP0000761D08" # no hit
# aeid_overview[["spid","hitcall","forced_hill"]][(aeid_overview["hitcall"]>0.1) & (aeid_overview["hitcall"]<0.9)] # ... to view and select
#spid = "TP0000818G08" # intermediate hit
#spid = "TP0000822F07" # intermediate hit
spid = "Tox21_110017_1"
spid_list = np.unique(df["spid"])
if isinstance(spid,int):
    spid = spid_list[spid]
hit = np.round(aeid_overview[aeid_overview["spid"]==spid]["hitcall"].values,7)

# Get info
aeid = assay_endpoint_info['aeid'].iloc[0]
signal_direction = assay_endpoint_info['signal_direction'].iloc[0]
assay_function_type = assay_endpoint_info['assay_function_type'].iloc[0]
cutoffs = get_cutoff() # Fetch these from the parquet file saved in fetch_raw_data() 
cutoff = cutoffs.iloc[0]['cutoff']
onesd = cutoffs.iloc[0]['onesd']
bmad = cutoffs.iloc[0]['bmad']

# Preprocessing, outlier removal
def running_mean(x, N):
    res = x.copy()*np.nan
    istart = int(np.ceil((N-1)/2))
    iend = int(len(x)-np.floor((N-1)/2))
    cumsum = np.cumsum(np.insert(x, 0, 0)) 
    res[istart:iend] = (cumsum[N:] - cumsum[:-N]) / float(N)
    res[0:istart] = np.nanmean(x[0:istart])
    res[iend:len(x)] = np.nanmean(x[iend:len(x)])
    return(res)
def remove_outliers(conc,resp,min_thresh=0.01):
    outliers = np.zeros(len(conc))
    # Fit spline and identify outliners as more than 4 sd above using residuals, iteratively (https://www.nature.com/articles/sdata201828)
    # spl = UnivariateSpline(conc,resp) 
    # pred = spl(conc) # Spline doesn't work well on many datasets...
    n_per_conc = len(np.unique(np.round(conc,2)))
    pred = running_mean(resp, int(n_per_conc*1.5)) # Simple solution: running mean over ~2 concentrations
    resid = np.abs(pred-resp) 
    finish = 0
    resid_not_outliers = resid.copy()
    while finish == 0:
        if sum(~np.isnan(resid_not_outliers))<4:
            finish=1 # Need at least 4 points to designate outliers
            continue
        if np.nanmax(resid[outliers==0])<min_thresh: # Finish marking outliers if the furthest resid is not further than the set minimum thresh
            finish = 1 #
            continue
        thresh = resid_not_outliers.copy() # Find the threshold for outliers as 5* standard dev of resids, not including maximum resid
        thresh[thresh==np.nanmax(thresh)] = np.nan
        thresh = 5*np.nanstd(thresh)
        out = np.where(resid_not_outliers > thresh)[0]
        if len(out)==0:
            finish = 1 # Finish finding outliers once none are identified
            continue
        out = np.where(resid_not_outliers == np.nanmax(resid_not_outliers[out]))[0]
        outliers[out] = 1
        resid_not_outliers[out] = np.nan
    if 1: # to troubleshoot, run manually
        fig, ax = plt.subplots()
        ax.plot(conc,resp,"bx")
        ax.plot(conc[outliers==1],resp[outliers==1],"ro")
        ax.plot(conc,pred,"g-")
        ax.set_xlabel('conc')
        ax.set_ylabel('resp')
        plt.savefig(os.path.join(ROOT_DIR, '../../figs/tmp.png'))  
        plt.savefig(os.path.join(ROOT_DIR, '../../figs/tmp.pdf'))  
        plt.show()
        plt.close()
    return(outliers==1)
df = df[df["spid"]==spid] # Restrict to this spid
rows = df[df["spid"]==spid]
order = np.argsort(rows["logc"])
rows["logc"] = np.array(rows["logc"])[order]
rows["resp"] = np.array(rows["resp"])[order]
outliers = remove_outliers(conc = rows["logc"],resp = rows["resp"],min_thresh=bmad)
df_raw = df.copy() # With outliers not removed
df_raw[df["spid"]==spid] = rows
rows["resp"][outliers] = np.nan
df["resp"][df["spid"]==id] = rows["resp"]

# Group to series
def group_datapoints_to_series(groups):
    def shrink_series(series):
        conc, resp = series.conc, series.resp
        uconc = np.unique(conc)
        exceeded = len(conc) > config['max_num_datapoints_per_series_threshold']
        return (list(uconc), [pd.Series(resp)[conc == c].median() for c in uconc]) if exceeded else (conc, resp)
    # Aggregate
    df = groups.agg(conc=('logc', lambda x: list(10 ** x)), resp=('resp', list)).reset_index()
    df = df[df.conc.apply(lambda x: not any(pd.isna(x)))]
    df = df[:config['enable_data_subsetting']] if config['enable_data_subsetting'] else df
    df['conc'], df['resp'] = zip(*df.apply(shrink_series, axis=1))
    return df
sample_groups = df.groupby(['aeid', 'spid']) # Group by assay and sample (eg. chemical) id
df = group_datapoints_to_series(sample_groups)

# Check eligibility for fitting
def check_to_fit(series):
    conc, resp = np.array(series.conc), np.array(series.resp)
    rmds = np.array([np.median(resp[conc == c]) for c in np.unique(conc)])
    enough_concentrations_tested = rmds.size >= config['min_num_median_responses_threshold']
    high_responses_exist = np.any(abs(rmds) >= 0.8 * cutoff)
    enough_concentrations_tested_but_responses_to_low = enough_concentrations_tested and not high_responses_exist
    enough_concentrations_tested_and_high_responses_exist = enough_concentrations_tested and high_responses_exist
    return (not enough_concentrations_tested, enough_concentrations_tested_but_responses_to_low, enough_concentrations_tested_and_high_responses_exist)

# Check the dataseries can be processed, eg. concentrations high enough and so on
no_fit_nan, no_fit_too_low, to_fit = check_to_fit(df.iloc[0])
df_to_fit = df.copy() # In this we fit anyway for comparison

# Curve-Fitting (on the datasets that can be fit)
def fit(series):
    conc = np.array(series.conc)
    resp = np.array(series.resp)
    signal_direction_is_bidirectional = signal_direction == 'bidirectional'

    # Fit curves  
    out = {}
    if config['force_hill']==1:
        models_to_fit = ['cnst', 'hill', 'gnls']
    else:
        models_to_fit = config['curve_fit_models']
    # Fit the models
    for fit_model in models_to_fit:
        mod = get_model(fit_model)
        x0 = mod('x0')(signal_direction_is_bidirectional, conc, resp)
        bounds = mod('bounds_bidirectional')(conc, resp) if signal_direction_is_bidirectional else get_model(fit_model)('bounds')(conc, resp)
        args = (conc, resp, mod('fun'))

        fit_result = minimize(get_negative_log_likelihood, x0=x0, bounds=bounds, args=args,
                                method=config['minimize_method'], tol=float(config['minimize_tol']),
                                options={'maxiter': int(config['minimize_maxiter']),
                                        'maxfun': int(config['minimize_maxfun'])})

        pars = {k: v for k, v in zip(mod('params'), fit_result.x)}
        ll = -fit_result.fun
        aic = 2 * len(pars) - 2 * ll
        out[fit_model] = {'pars': pars, 'll': ll, 'aic': aic}
    # Force to hill if required
    if config['force_hill']==1:
        aics = {fit_model: out[fit_model]['aic'] for fit_model in out.keys()}
        best_aic_model = min({m: aics[m] for m in aics if m != "cnst"}, key=lambda k: aics[k])
        if best_aic_model == "gnls": # If gnls is the best model, reject points above top, refit hill.
            forced_hill = 1
            ps = out[best_aic_model]['pars']
            ps_list = list(ps.values())
            pred = get_model(best_aic_model)('fun')(conc, *ps_list[:-1]).tolist()
            top = pred[np.argmax(np.abs(pred))]  # top is taken to be highest model value
            inverse_function = get_model(best_aic_model)('inv') # The inverse of the function is used to relate back to all the required outputs
            actop = inverse_function(top - np.sign(top) * 1e-12, *ps_list[:-1], conc)
            resp_h = resp[conc<=actop]
            conc_h = conc[conc<=actop]
            if len(resp_h)<5: # If no points are above the top; sometimes happens when data is actually constant; filtered out in hits
                resp_h = resp.copy(); conc_h = conc.copy()
            # Refit the hill
            mod = get_model("hill")
            x0 = mod('x0')(signal_direction_is_bidirectional, conc_h, resp_h)
            bounds = mod('bounds_bidirectional')(conc_h, resp_h) if signal_direction_is_bidirectional else get_model("hill")('bounds')(conc_h, resp_h)
            args = (conc_h, resp_h, mod('fun'))
            fit_result = minimize(get_negative_log_likelihood, x0=x0, bounds=bounds, args=args,
                                method=config['minimize_method'], tol=float(config['minimize_tol']),
                                options={'maxiter': int(config['minimize_maxiter']),
                                        'maxfun': int(config['minimize_maxfun'])})
            pars = {k: v for k, v in zip(mod('params'), fit_result.x)}
            ll = -fit_result.fun
            aic = 2 * len(pars) - 2 * ll
            out["hill"] = {'pars': pars, 'll': ll, 'aic': aic}
        else:
            forced_hill = 0
        out["forced_hill"] = forced_hill
    return out
desc = get_msg_with_elapsed_time(f"☄️  -> Curve-Fitting: ")
it = tqdm(df_to_fit.iterrows(), total=df_to_fit.shape[0], desc=desc, bar_format=custom_format)
fit_params = Parallel(n_jobs=nj)(delayed(fit)(i) for _, i in it) if p else [fit(i) for _, i in it] # fit each of the chosen curves and return params, aic, etc.
df_fitted = df_to_fit.assign(fit_params=fit_params)

# Start the plot with the basic data and outliers
fig, ax = plt.subplots(1,1, figsize = (6,8))
conc = np.array(df_fitted.iloc[0].conc)
resp = np.array(df_fitted.iloc[0].resp)
conc_raw = np.array(df_raw["logc"])
resp_raw = np.array(df_raw["resp"])
ax.plot(conc_raw[outliers==1],resp_raw[outliers==1],"ro")
ax.plot(np.log10(conc),resp,"bx",label=str(hit))
ax.set_xlabel('conc')
ax.set_ylabel('resp')

# Add cutoff
ax.plot(np.log10(conc[np.argsort(conc)]),resp*0+cutoff,"c-",label="cutoff")
tmp = np.unique(conc)[np.argsort(np.unique(conc))][2]
cnst = np.nanmean(resp[conc<tmp])
#ax.plot(np.log10(conc[np.argsort(conc)]),resp*0+cnst,"r-",label="cnst")
ax.plot(np.log10(conc[np.argsort(conc)]),resp*0,"r-",label="cnst") # ...constant model is just 0

params = df_fitted.iloc[0].fit_params.copy()
forced_hill = params["forced_hill"]
del params["forced_hill"]

# Get the best model
aics = {fit_model: params[fit_model]['aic'] for fit_model in params.keys()}
if len(aics) == 0:
    best_aic_model = "None"
if 'cnst' in aics and len(aics) == 1:
    best_aic_model = "cnst"
else:
    best_aic_model = min({m: aics[m] for m in aics if m != "cnst"}, key=lambda k: aics[k])

if params is None:
    hitcall = 0
else:
    # Add the gnls model fit
    model = "gnls"
    # Work through the fit calling
    ps = params[model]['pars']
    ps_list = list(ps.values())
    pred = get_model(model)('fun')(conc, *ps_list[:-1]).tolist()
    rmse = np.sqrt(np.mean((resp - pred) ** 2))
    bmr = onesd * config['bmr_scale']  # bmr_scale is default 1.349
    top = pred[np.argmax(np.abs(pred))]  # top is taken to be highest model value
    # The inverse of the function is used to relate back to all the required outputs
    inverse_function = get_model(model)('inv')
    ac50 = inverse_function(.5 * top, *ps_list[:-1], conc)
    ac95 = inverse_function(.95 * top, *ps_list[:-1], conc)
    actop = inverse_function(top - np.sign(top) * 1e-12, *ps_list[:-1], conc)
    acc = inverse_function(np.sign(top) * cutoff, *ps_list[:-1], conc) if cutoff <= abs(top) else np.nan
    ac1sd = inverse_function(np.sign(top) * onesd, *ps_list[:-1], conc) if onesd <= abs(top) else np.nan
    bmd = inverse_function(np.sign(top) * bmr, *ps_list[:-1], conc) if bmr <= abs(top) else np.nan
    # Add to the fig
    concfill = np.arange(np.nanmin(conc),np.nanmax(conc),(np.nanmax(conc)-np.nanmin(conc))/1000)
    predfill = get_model(model)('fun')(concfill, *ps_list[:-1]).tolist()
    ax.plot(np.log10(concfill),predfill,"g",label="gnls") # The fit
    ax.plot(np.log10(acc),np.sign(top) * cutoff,"go",label="acc")
    ax.plot(np.log10(ac50),.5 * top,"gx",label="ac50")
    ax.plot(np.log10(actop),top,"gd",label="actop")

    # Add the hill model fit
    model = "hill"
    # Deal with the forced hill
    if forced_hill == 1:
        actop_gnls = actop
        resp = resp[conc<=actop_gnls]
        conc = conc[conc<=actop_gnls]
        if len(resp)<5: # If no points are above the top; sometimes happens when data is actually constant; filtered out in hits
            resp = np.array(df_fitted.iloc[0].resp); conc = np.array(df_fitted.iloc[0].conc)
    # Work through the fit calling
    ps = params[model]['pars']
    ps_list = list(ps.values())
    pred = get_model(model)('fun')(conc, *ps_list[:-1]).tolist()
    rmse = np.sqrt(np.mean((resp - pred) ** 2))
    bmr = onesd * config['bmr_scale']  # bmr_scale is default 1.349
    top = pred[np.argmax(np.abs(pred))]  # top is taken to be highest model value
    # The inverse of the function is used to relate back to all the required outputs
    inverse_function = get_model(model)('inv')
    ac50 = inverse_function(.5 * top, *ps_list[:-1], conc)
    ac95 = inverse_function(.95 * top, *ps_list[:-1], conc)
    actop = inverse_function(top - np.sign(top) * 1e-12, *ps_list[:-1], conc)
    acc = inverse_function(np.sign(top) * cutoff, *ps_list[:-1], conc) if cutoff <= abs(top) else None
    ac1sd = inverse_function(np.sign(top) * onesd, *ps_list[:-1], conc) if onesd <= abs(top) else None
    bmd = inverse_function(np.sign(top) * bmr, *ps_list[:-1], conc) if bmr <= abs(top) else None
    # Add to the fig
    concfill = np.arange(np.nanmin(conc),np.nanmax(conc),(np.nanmax(conc)-np.nanmin(conc))/1000)
    predfill = get_model(model)('fun')(concfill, *ps_list[:-1]).tolist()
    ax.plot(np.log10(concfill),predfill,"m",label="hill") # The fit
    ax.plot(np.log10(acc),np.sign(top) * cutoff,"mo",label="acc")
    ax.plot(np.log10(ac50),.5 * top,"mx",label="ac50")
    ax.plot(np.log10(actop),top,"md",label="actop")
ax.legend()
plt.savefig(os.path.join(ROOT_DIR, '../../figs/fits_'+str(aeid)+"_"+str(spid)+"_"+best_aic_model+"_fh-"+str(forced_hill)+'.png'))  
plt.savefig(os.path.join(ROOT_DIR, '../../figs/fits_'+str(aeid)+"_"+str(spid)+"_"+best_aic_model+"_fh-"+str(forced_hill)+'.pdf'))  
    
