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

from src.pipeline.pipeline_constants import custom_format
from src.pipeline.models.models import get_model
from src.pipeline.models.objective_function import get_negative_log_likelihood
from src.pipeline.pipeline_helper import get_msg_with_elapsed_time, get_cutoff, init_aeid, load_method
from src.pipeline.pipeline_methods import mc6_mthds
from src.pipeline.models.track_fitted_params import track_fitted_params

def process(assay_endpoint_info, df, config, logger):
    """
    Process concentration-response data.

    This function processes concentration-response data stored in a DataFrame. It performs various steps such as
    grouping datapoints, curve fitting, and hit calling for each concentration-response series.

    Args:
        assay_endpoint_info (pandas.DataFrame): The DataFrame containing assay endpoint information.
        df (pandas.DataFrame): The DataFrame containing concentration-response data.
        config (dict): Configuration settings for data processing.
        logger: Logger object for logging messages.

    Returns:
        pandas.DataFrame: A DataFrame with processed concentration-response data.
    """
    aeid = assay_endpoint_info['aeid'].iloc[0]
    signal_direction = assay_endpoint_info['signal_direction'].iloc[0]
    assay_function_type = assay_endpoint_info['assay_function_type'].iloc[0]

    cutoffs = get_cutoff() # Fetch these from the parquet file saved in fetch_raw_data() 
    cutoff = cutoffs.iloc[0]['cutoff']
    onesd = cutoffs.iloc[0]['onesd']
    bmad = cutoffs.iloc[0]['bmad']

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
        n_per_conc = len(conc)/len(np.unique(np.round(conc,2)))
        N = np.nanmin([int(n_per_conc*1.5),len(conc)])
        pred = running_mean(x=resp, N=N) # Simple solution: running mean over ~2 concentrations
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
            out = resid_not_outliers > thresh
            if sum(out)==0:
                finish = 1 # Finish finding outliers once none are identified
                continue
            out = resid_not_outliers == np.nanmax(resid_not_outliers[out])
            outliers[out] = 1
            resid_not_outliers[out] = np.nan
        if 0: # to troubleshoot, run manually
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

    def group_datapoints_to_series(groups):
        """
        Group datapoints into concentration-response series.

        Args:
            groups (pandas.GroupBy): Grouped data by assay endpoint and substance.

        Returns:
            pandas.DataFrame: DataFrame with grouped concentration-response series.
        """

        def shrink_series(series):
            """
            Shrink a concentration-response series if it contains too many datapoints.

            This function takes a concentration-response series and checks if it contains too many datapoints to handle,
            which is often the case for positive control chemicals. If the series exceeds the specified threshold,
            it shrinks the series by calculating the median response for each unique concentration.

            Args:
                series (pandas.Series): A series containing concentration and response data.

            Returns:
                tuple: A tuple containing two lists - the shrunk concentrations and corresponding median responses,
                       or the original concentration and response if not exceeded.
            """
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

    def check_to_fit(series):
        """
        Check if a series is eligible for curve fitting.

        Args:
            series (pandas.Series): A series containing concentration-response data.

        Returns:
            bool: True if the series is eligible for curve fitting, False otherwise.
        """
        conc, resp = np.array(series.conc), np.array(series.resp)
        rmds = np.array([np.median(resp[conc == c]) for c in np.unique(conc)])
        enough_concentrations_tested = rmds.size >= config['min_num_median_responses_threshold']
        high_responses_exist = np.any(abs(rmds) >= 0.8 * cutoff)
        enough_concentrations_tested_but_responses_to_low = enough_concentrations_tested and not high_responses_exist
        enough_concentrations_tested_and_high_responses_exist = enough_concentrations_tested and high_responses_exist
        return (not enough_concentrations_tested, enough_concentrations_tested_but_responses_to_low, enough_concentrations_tested_and_high_responses_exist)

    def fit(series):
        """
        Fit concentration-response data to curve models.

        Args:
            series (pandas.Series): A series containing concentration-response data.

        Returns:
            dict: Dictionary containing fit results for various curve models.
        """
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
                # Refit the fill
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
                out["gnls"]['aic'] = 100000+actop # Make sure the gnls not chosen in hit calling
        return out

    def hit(series):
        """
        Perform hit calling on a series.

        Args:
            series (pandas.Series): A series containing concentration-response data and fit results.

        Returns:
            dict: Dictionary containing hit call results for the series.
        """

        best_aic_model, hitcall, top, ac50, ac95, acc, actop, bmd, ac1sd, rmse, fitc, confidence_braun, forced_hill = \
            None, None, None, None, None, None, None, None, None, None, None, None, 0
        conc, resp, params = np.array(series.conc), np.array(series.resp), series.fit_params

        if params is None:
            hitcall = 0
        else:
            aics = {fit_model: params[fit_model]['aic'] for fit_model in params.keys()}

            if len(aics) == 0:
                return {"best_aic_model": "none"}

            if 'cnst' in aics and len(aics) == 1:
                return {"best_aic_model": "cnst"}
            
            # Deal with the forced hill
            if config['force_hill']==1:
                if aics["gnls"]>100000:
                    forced_hill = 1 # Keep track of whether the hill fit was forced
                    actop_gnls = aics["gnls"]-100000
                    resp = resp[conc<=actop_gnls]
                    conc = conc[conc<=actop_gnls]
                    if len(resp)<5: # If no points are above the top; sometimes happens when data is actually constant; filtered out in hits
                        resp = np.array(series.resp); conc = np.array(series.conc)

            # Work through the fit calling
            best_aic_model = min({m: aics[m] for m in aics if m != "cnst"}, key=lambda k: aics[k])
            rel_likelihood = np.exp((aics[best_aic_model] - aics["cnst"]) / 2) if aics[best_aic_model] <= aics[
                "cnst"] else 1 # likelihood compared to constant model
            ps = params[best_aic_model]['pars']
            ps_list = list(ps.values())
            ll = params[best_aic_model]['ll']
            pred = get_model(best_aic_model)('fun')(conc, *ps_list[:-1]).tolist()
            if 0: # to troubleshoot, run manually
                fig, ax = plt.subplots()
                concfill = np.arange(np.nanmin(conc),np.nanmax(conc),(np.nanmax(conc)-np.nanmin(conc))/50)
                pred = get_model(best_aic_model)('fun')(concfill, *ps_list[:-1]).tolist()
                ax.plot(conc,resp,"bx")
                ax.plot(concfill,pred,"r")
                if forced_hill==1:
                    ax.set_title("forced hill")
                else:
                    ax.set_title(best_aic_model)
                ax.set_xlabel('conc')
                ax.set_ylabel('resp')
                plt.savefig(os.path.join(ROOT_DIR, '../../figs/tmp.png'))  
            rmse = np.sqrt(np.mean((resp - pred) ** 2))
            bmr = onesd * config['bmr_scale']  # bmr_scale is default 1.349
            top = pred[np.argmax(np.abs(pred))]  # top is taken to be highest model value

            # The inverse of the function is used to relate back to all the required outputs
            inverse_function = get_model(best_aic_model)('inv')
            ac50 = inverse_function(.5 * top, *ps_list[:-1], conc)
            ac95 = inverse_function(.95 * top, *ps_list[:-1], conc)
            actop = inverse_function(top - np.sign(top) * 1e-12, *ps_list[:-1], conc)
            acc = inverse_function(np.sign(top) * cutoff, *ps_list[:-1], conc) if cutoff <= abs(top) else None
            ac1sd = inverse_function(np.sign(top) * onesd, *ps_list[:-1], conc) if onesd <= abs(top) else None
            bmd = inverse_function(np.sign(top) * bmr, *ps_list[:-1], conc) if bmr <= abs(top) else None

            # with warnings.catch_warnings(record=True) as w:
            #     warnings.filterwarnings("error", category=RuntimeWarning)
            #     try:
            #         ac50 = inverse_function(.5 * top, *ps_list[:-1], conc)
            #     except RuntimeWarning as rw:
            #         traceback_info = traceback.format_exc()
            #         print(top, ps_list[:-1])
            #         print(traceback_info)
            #         print("Caught a RuntimeWarning:", rw)
            #     except Exception as e:
            #         print("Caught an exception:", e)

            # Hitcall
            # Each p_i represents the odds of the curve being a hit according to different criteria;
            p1 = 1 - rel_likelihood  # p1 represents probability that constant model is correct

            p2 = 1
            unique_conc = np.unique(conc)
            for c in unique_conc:
                # multiply odds of each point falling below cutoff to get odds of all falling below,
                # use lower tail for positive top and upper tail for neg top
                median_resp = np.median(resp[conc == c])
                p = t.cdf(x=median_resp, loc=np.sign(top) * cutoff, scale=np.exp(ps['er']), df=4)
                p2 *= p if top < 0 else 1 - p
            p2 = 1 - p2  # odds of at least one point above cutoff

            # p3: get loglikelihood of top exactly at cutoff, use likelihood profile test
            # to calculate probability of being above cutoff
            ps_list[0] = get_model(best_aic_model)('scale')(cutoff, conc, ps_list)
            ll_cutoff = -get_negative_log_likelihood(params=ps_list, conc=conc, resp=resp,
                                                     fit_model=get_model(best_aic_model)(
                                                         'fun'))  # get log-likelihood at cutoff

            if abs(top) >= cutoff:
                p3 = (1 + chi2.cdf(2 * (ll - ll_cutoff), 1)) / 2
            else:
                p3 = (1 - chi2.cdf(2 * (ll - ll_cutoff), 1)) / 2

            hitcall = p1 * p2 * p3  # multiply three probabilities to get continuous hit odds overall

            # Confidence according to Georg Braun's method:
            # 1. "Confidence factor": 0.5 if less than 2 concs above the ACbenchmark or less than 2 replicates (?), else 1 (this is super arbitrary!!)
            # Two INDEPENDENT concentrations is what is meant here
            if len(conc[conc>actop])<2:
                confidence_factor = 0.5
            else:
                confidence_factor = 1
            # 2. Ratio of ACb and it's error: (1-abs(as.numeric(SEM_ACIR1.5/as.numeric(ACIR1.5_log))))
            # SE_ACIR1.5 is found with error propagation from AC50 and slope
                # error in AC50 is given by the loglogisticregression from tcpl...
                # This is the induction ratio of 1.5 from the baseline
            if acc is not None and ac1sd is not None:
                ratio = 1-np.abs(ac1sd/acc)
            else: 
                ratio = 0.001 # If the top is lower than the cutoff, give a low conf here
            # 3. Cox_snell R2, corrected (Nagelkerke correction for range)
            ll = np.abs(params[best_aic_model]['ll'])
            ll_cnst = np.abs(params['cnst']['ll'])
            psR2_coxsnell = 1-(ll_cnst/ll)**(2/sum(~np.isnan(series["resp"])))
            upper_bound = 1-ll_cnst**(2/sum(~np.isnan(series["resp"])))
            psR2corr_coxsnell = np.abs(psR2_coxsnell/upper_bound)
            # Multiply 1-3; then they use a cutoff of 0.7
            # confidence_braun = confidence_factor*ratio*psR2corr_coxsnell
            # This is particularly useful to identify borderline curves which then need further investigation
            # However, the overall formulation is not so good for regression: The "factor" is a bit arbitrary, and the ratio is hard to calculate
            # Therefore just save the psR2corr_coxsnell
            # Perhaps probability_hit * psR2 will work well?
            confidence_braun = psR2corr_coxsnell
        
        # Compute fit category (fitc), see https://www.frontiersin.org/articles/10.3389/ftox.2023.1275980
        # These are the (somewhat arbitrary) fitcall categories...
        fitc = compute_fitc(ac50, ac95, conc, hitcall, top)
        if fitc is None:
            fitc = 2

        out = {'best_aic_model': best_aic_model, 'hitcall': hitcall, 'confidence_braun': confidence_braun, 'top': top, 'ac50': ac50, 'ac95': ac95, 'acc': acc,
               'actop': actop, 'bmd': bmd, 'ac1sd': ac1sd, 'fitc': int(fitc), 'forced_hill': forced_hill}

        cautionary_flag_true = None
        if fitc >= 13:
            info = out.copy()
            info['cutoff'] = cutoff
            info['bmad'] = bmad
            info['resp'] = resp
            info['conc'] = conc
            info['rmse'] = rmse
            info['bidirectional'] = signal_direction == 'bidirectional'
            info['cell_viability_assay'] = assay_function_type.endswith('viability')
            cautionary_flags = [mc6_mthds(mthd, info) for mthd in load_method(lvl=6, aeid=aeid, config=config)]
            cautionary_flag_true = [key for flag_result in cautionary_flags for key, value in flag_result.items() if value]
            cautionary_flag_true = cautionary_flag_true if cautionary_flag_true else []
        out['cautionary_flags'] = [] if cautionary_flag_true is None else cautionary_flag_true

        return out

    def compute_fitc(ac50, ac95, conc, hitcall, top):
        cutoff_upper = 1.2 * cutoff
        cutoff_lower = 0.8 * cutoff
        min_conc, max_conc = np.min(conc), np.max(conc)

        fitc = 2 # Category = Cannot determine fit, eg. no hit call made
        if hitcall >= config['activity_threshold']: # hits
            if abs(top) <= cutoff_upper:
                if ac50 <= min_conc:
                    fitc = 36
                elif ac50 > min_conc and ac95 < max_conc:
                    fitc = 37
                elif ac50 > min_conc and ac95 >= max_conc:
                    fitc = 38
            elif abs(top) > cutoff_upper:
                if ac50 <= min_conc:
                    fitc = 40
                elif ac50 > min_conc and ac95 < max_conc:
                    fitc = 41
                elif ac50 > min_conc and ac95 >= max_conc:
                    fitc = 42
        elif hitcall < config['activity_threshold']: # not hits
            if top and abs(top) < cutoff_lower:
                fitc = 13
            elif top and abs(top) >= cutoff_lower:
                fitc = 15
        else:
            fitc = 2

        return fitc

    # Preprocessing
    nj = config['n_jobs']
    p = nj != 1
    if config["enable_outlier_removal"]==1:
        for id in np.unique(df["spid"]): # Remove outliers if desired
            print("Outlier removal: "+id)
            rows = df[df["spid"]==id]
            order = np.argsort(rows["logc"])
            rows["logc"] = np.array(rows["logc"])[order]
            rows["resp"] = np.array(rows["resp"])[order]
            outliers = remove_outliers(conc = rows["logc"],resp = rows["resp"],min_thresh=bmad)
            # time.sleep(1) # For looking at figures...
            rows["resp"][outliers] = np.nan
            df["resp"][df["spid"]==id] = rows["resp"]
    sample_groups = df.groupby(['aeid', 'spid']) # Group by assay and sample (eg. chemical) id
    logger.info(f"💻 Processing (fit ({signal_direction}) & hit) {len(sample_groups)} concentration-response series")
    df = group_datapoints_to_series(sample_groups)
    desc = get_msg_with_elapsed_time(f"🛠️  -> Preprocessing:  ")
    it = tqdm(df.iterrows(), total=df.shape[0], desc=desc, bar_format=custom_format)

    # Check the dataseries can be processed, eg. concentrations high enough and so on
    # Each series is marked as fit or not 
    no_fit_nan, no_fit_too_low, to_fit = zip(*Parallel(n_jobs=nj)(delayed(check_to_fit)(i) for _, i in it) if p else [check_to_fit(i) for _, i in it])
    mask_no_fit_nan = pd.Series(no_fit_nan)
    mask_no_fit_too_low = pd.Series(no_fit_too_low)
    mask_to_fit = pd.Series(to_fit)
    df = df.reset_index()
    df_to_fit = df[mask_to_fit].reset_index(drop=True)
    df_no_fit_nan = df[mask_no_fit_nan].reset_index(drop=True)
    df_no_fit_too_low = df[mask_no_fit_too_low].reset_index(drop=True)

    # Curve-Fitting (on the datasets that can be fit)
    desc = get_msg_with_elapsed_time(f"☄️  -> Curve-Fitting: ")
    it = tqdm(df_to_fit.iterrows(), total=df_to_fit.shape[0], desc=desc, bar_format=custom_format)
    fit_params = Parallel(n_jobs=nj)(delayed(fit)(i) for _, i in it) if p else [fit(i) for _, i in it] # fit each of the chosen curves and return params, aic, etc.
    df_fitted = df_to_fit.assign(fit_params=fit_params)
    df_no_fit_nan['fit_params'] = None
    df_no_fit_too_low['fit_params'] = None
    if config['enable_curve_fit_parameter_tracking']:
        track_fitted_params(df_fitted['fit_params'])

    # Hit-Calling, calculating probabilities and so on also
    df_no_fit_nan['hitcall'] = None
    df_no_fit_too_low['hitcall'] = 0
    df = pd.concat([df_fitted, df_no_fit_nan, df_no_fit_too_low]).reset_index(drop=True)
    desc = get_msg_with_elapsed_time(f"🚥  -> Hit-Calling:   ")
    it = tqdm(df.iterrows(), desc=desc, total=df.shape[0], bar_format=custom_format)
    res = pd.DataFrame(Parallel(n_jobs=nj)(delayed(hit)(i) for _, i in it)) if p \
        else df.apply(lambda i: hit(i), axis=1, result_type='expand')
    df[res.columns] = res

    # df = pd.concat([df_fitted, df_no_fit])
    for col in config['output_cols_filter']:
        if col not in df.columns:
            df[col] = None

    return df
