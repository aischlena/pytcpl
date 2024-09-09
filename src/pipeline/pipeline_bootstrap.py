import cProfile
import traceback
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# parent_dir = os.path.abspath(os.path.join("/data/eliza/pytcpl/src/pipeline", "../.."))
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(parent_dir)

from src.pipeline.pipeline_constants import ROOT_DIR, PROFILER_PATH, LOG_DIR_PATH
from src.pipeline.pipeline_helper import load_config, prolog, launch, launch_script, fetch_raw_data, bye, write_output, epilog, get_cutoff
from src.pipeline.pipeline_core import process

n_bootstraps = 300
np.random.seed(10)

def implement_bootstrap(df,bt_noise):
    df_bt = df.copy()
    df_bt["resp"] = np.nan
    ids = [ "_".join(list(( s, str(int(1*c)) ))) for s,c in zip(df["spid"],df["logc"]) ]
    # Within each "id" (concentration level for a chemical) Watt et al. conduct bootstrapping with replacement, to preserve the number of points at each level
    # Important is to set the multiplier for c, which determines how close concentrations must be to consider them a group
    # I have set it to 1 for the moment, which means all concs in the same order of magnitude are grouped 
    concs = [ str(int(1*c)) for c in df["logc"] ] # (levels found are from -2 to 3)
    for id in ids:
        tmp = np.array(df["resp"][[id==i for i in ids]])
        i = [ int(x) for x in np.floor(np.random.uniform(0,len(tmp),len(tmp))) ]
        tmp = tmp[i] # Resampled with replacement
        tmp = tmp + np.random.normal(0,bt_noise,len(tmp)) # Add noise according to the set level
        df_bt["resp"][[id==i for i in ids]] = tmp
    if 0: # Plot to check if desired
        fig, ax = plt.subplots()
        ax.plot(df["resp"],df_bt["resp"],"bx")
        ax.plot(df["resp"],df["resp"],"r-")
        ax.set_xlabel('original')
        ax.set_ylabel('bootstrap')
        plt.savefig(os.path.join(ROOT_DIR, '../../figs/tmp.png'))  
        plt.close()
    return df_bt

def pipeline(config, config_path):
    """
    Execute the data processing pipeline for a list of assay endpoints.

    This function executes the complete data processing pipeline for a list of assay endpoints. The pipeline includes
    data retrieval, preprocessing, modeling, and output writing for each assay endpoint.

    Args:
        config (dict): A dictionary containing configuration parameters for the pipeline.
        confg_path (str): The path to the configuration file.

    Returns:
        None

    Note:
    This function iterates over a list of assay endpoint IDs and performs the following steps for each endpoint:
    1. Launches the processing instance and prepares the logging.
    2. Retrieves raw data for the given assay endpoint.
    3. Processes the raw data according to the provided configuration.
    4. Writes the processed output data.
    5. Finalizes the processing for the endpoint.
    If an exception occurs during processing, an error message is logged and written to an error file.

    """
    instance_id, instances_total, aeid_list, logger = launch_script(config, config_path)
    for aeid in aeid_list[0:50]:
        try:
            assay_endpoint_info = prolog(aeid, instance_id)
            df = fetch_raw_data()
            bt_noise = get_cutoff()["bmad"].iloc[0] # Use the bmad for noise in the bootstrap, like in Watt et al. 2018
            for bt in np.arange(0,n_bootstraps):
                print("Bootstrap",bt)
                df_bt = implement_bootstrap(df,bt_noise)
                df_bt = process(assay_endpoint_info, df_bt, config, logger)
                write_output(df_bt)
                # Move the output to the bootstraps folder
                oldname = os.path.join(ROOT_DIR, '../../data/output/'+aeid+config['file_format'])
                newname = os.path.join(ROOT_DIR, '../../data/output/bootstraps_hit-prob-pR2/bt-'+str(bt)+"_"+aeid+config['file_format'])
                os.rename(oldname,newname)
            # Finally, also reprocess and add the "true" data
            df = process(assay_endpoint_info, df, config, logger)
            write_output(df)
            epilog()
        except Exception as e:
            traceback_info = traceback.format_exc()
            error_file_path = os.path.join(LOG_DIR_PATH, f"errors_{instance_id}.log")
            with open(error_file_path, "a") as f:
                err_msg = f"Assay endpoint with aeid={aeid} failed: {e}"
                logger.error(err_msg)
                print(err_msg, file=f)
                print(traceback_info, file=f)
    bye()

if __name__ == '__main__':
    config, config_path = load_config()
    if config['enable_profiling']:
        with cProfile.Profile() as pr:
            pipeline(config, config_path)
        pr.dump_stats(os.path.join(ROOT_DIR, PROFILER_PATH))
    else:
        pipeline(config, config_path)
