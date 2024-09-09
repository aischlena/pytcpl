
import sys
import os
import time
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors
from datetime import datetime
pd.options.mode.chained_assignment = None  # default='warn'

parent_dir = "/data/eliza/pytcpl/"
sys.path.append(parent_dir)

from src.pipeline.pipeline_constants import ROOT_DIR, AEIDS_LIST_PATH
from src.pipeline.pipeline_helper import load_config,  query_db

config, config_path = load_config()
global CONFIG
CONFIG = config

with open(AEIDS_LIST_PATH, 'r') as file:
    aeids_list = [line.strip() for line in file]

# Copy all files that were processed in the wrapup (with hitcall_c, valid? to a diff folder)
# And also import here for viewing
aeid_results = dict()
for aeid in aeids_list[0:100]:
    path = os.path.join(ROOT_DIR, '../../data/output/'+aeid+'.parquet.gzip')
    if not os.path.exists(path):
        print("AEID",aeid,": No file; skipping")
        aeid_results[aeid] = None
        continue
    time_processed = datetime.fromtimestamp(os.path.getmtime(path))
    #print("AEID",aeid,": Processed on",time_processed)
    # Copy
    path_new = os.path.join(ROOT_DIR, '../../data/output_final/'+aeid+'.parquet.gzip')
    shutil.copyfile(path, path_new)
    # Import
    df_overview = pd.read_parquet(path)
    if sum(df.columns=="hitcall_c")==0:
        continue
    aeid_results[aeid] = df

for aeid in aeids_list[0:100]:
    df = aeid_results[aeid]

#%% Create an output file as input for ML

# Add a cytotoxicity probability here!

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


### THIS part not used: not so efficient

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