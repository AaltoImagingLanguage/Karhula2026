import sys
sys.path.append('../../model')
import pickle
import numpy as np
import time
import cupy as cp 
import rpy2.robjects as robjects
from cupyx.scipy.linalg import solve_triangular
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from model import ln_BRRR
from load_data import load_data_cp

## PARAMETER COMBINATIONS ###
# list of lists of [n_iter, rank, nu, a1, a2, a_sigma, b_sigma, omega_coef]
param_list = [1000, 10, 1, 2.1, 3.1, 1000, 0.01, 1]
#############################
###### BRRR PARAMETERS ######
n_iterations        = param_list[0]
brr_rank            = param_list[1]
local_shrinkage_nu  = param_list[2]
a1                  = param_list[3]
a2                  = param_list[4]
a_sigma             = param_list[5]
b_sigma             = param_list[6]
Omega_coefficient   = param_list[7]
#############################

# load cortical ROI indices
good_ind = cp.loadtxt("../../../utility_files/selected_ind_conn.txt", dtype="int", delimiter=" ")
good_ind = good_ind - 1

# Load subject ids and data
cv_fold = int(snakemake.params["cv_fold"])
cv_folds = [1,2,3,4,5]
cv_folds.remove(cv_fold)

subj_ids = []
for fold in cv_folds:
    subjs = np.loadtxt(f"../../../utility_files/cv{fold}.txt", dtype="str", delimiter=" ")
    subjs = subjs.tolist()
    subj_ids = subj_ids + subjs

freqband = snakemake.params["freq_band"]
metric = "plv"

meas_ids = [3,4] # 3-4 resting state, 6-7 working memory, 8-9 story task, 10-11 math task
# The task in the output file name must be changed manually in the conn_cvsnake.py file to match meas_ids
datafolder = f"../../../../statistics/conn/{metric}/" + freqband + "/"

Ymat = load_data_cp(subj_ids=subj_ids, datafolder=datafolder, meas_ids=meas_ids)
Ymat = Ymat[:,good_ind]
Ymat = cp.array(Ymat)

###### DATA PARAMETERS ######
n_responses = Ymat.shape[1]
n_observations = len(subj_ids) * len(meas_ids)
n_subjects = len(subj_ids)
n_covariates = len(subj_ids)
n_observations_per_subject = len(meas_ids)
observations_per_subject = np.array(n_observations_per_subject)
#############################
rnd_seed = np.random.randint(1, 10000)

# Run lnBRRR initializations and Gibbs sampling
lnbrrr = ln_BRRR(rnd_seed)

# Create X matrix
Xmat = lnbrrr.simulate_onehotencoded_covariates(n_observations=n_observations, n_subjects=n_subjects, n_observations_per_subject=n_observations_per_subject)

# Initialize with LDA
model = lnbrrr.initialise_model_with_LDA(n_observations=n_observations, n_responses=n_responses, n_covariates=n_covariates, n_subjects=n_subjects, rank=brr_rank, local_shrinkage_nu=local_shrinkage_nu, 
                                  a1=a1, a2=a2, a_sigma=a_sigma, b_sigma=b_sigma, Omega_coefficient=Omega_coefficient, responses=Ymat, observations_per_subject=observations_per_subject)

# Run Gibbs sampler
results = lnbrrr.gibbs_sampler(responses=Ymat, covariates=Xmat, model=model, n_iterations=n_iterations, rank=brr_rank, local_shrinkage_nu=local_shrinkage_nu, a1=a1, a2=a2, a_sigma=a_sigma, b_sigma=b_sigma, Omega_coefficient=Omega_coefficient, start_time=None, logger=None)

# Save results
with open(snakemake.output[0], 'wb') as f:
    pickle.dump(results, f)