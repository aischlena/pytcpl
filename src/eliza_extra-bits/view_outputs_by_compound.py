
import sys
import os
import numpy as np
import pandas as pd
import glob
import matplotlib.pyplot as plt
from matplotlib import colors
from datetime import datetime
pd.options.mode.chained_assignment = None  # default='warn'

parent_dir = "/data/eliza/pytcpl/"
sys.path.append(parent_dir)

from src.pipeline.pipeline_constants import ROOT_DIR, AEIDS_LIST_PATH
from src.pipeline.pipeline_helper import load_config

config, config_path = load_config()
global CONFIG
CONFIG = config

def check_unique(x):
    res = len(x)-len(np.unique(x))
    return(res)

with open(AEIDS_LIST_PATH, 'r') as file:
    aeids_list = [line.strip() for line in file]

compounds_files_list = glob.glob(os.path.join(ROOT_DIR, '../../data/output_compounds/*.parquet.gzip'))
chem = [ s.split(".parq")[0].split("unds/")[1] for s in compounds_files_list ]

compound_results = dict()
for i, f in enumerate(compounds_files_list):
    time_processed = datetime.fromtimestamp(os.path.getmtime(f))
    print("Chem",chem[i],": Processed on",time_processed)
    compound_results[chem[i]] = pd.read_parquet(f)

# Look for duplicate results, eg. an aeid run more than once for a chemical...
for i, c in enumerate(chem):
    df = compound_results[c]
    if check_unique(df["aeid"])!=0:
        print(c," - number of duplicates = ",str(check_unique(df["aeid"])))
# All are unique...
