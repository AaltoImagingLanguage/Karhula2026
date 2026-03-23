import sys
import os
sys.path.append('../../model')
import numpy as np
import pickle
import scipy

"""
Compute the mean scaled gamma matrices for brain-level visualization
"""

# load cortical ROI indices. if spectra models are compared, use goodind_spec.txt
roi_ind = np.loadtxt("../../../utility_files/selected_ind_conn.txt", dtype="int", delimiter=" ")
roi_ind = roi_ind - 1

tasks = ['rest', 'wm', 'story', 'math']
freq = 'gamma'   # leave empty ('') if power spectra is used
fc_metric = 'plv'   # leave empty ('') if power spectra is used
n_features = 1891   # 1891 when functional connectivity with the selected ROIs is used, 1302 when PSD with the selected ROIs and frequency bins from Leppäaho et al. (2019) are used
latent_rank = 10
n_iter = 1000
results_path = "../../../../model_output"  # change according to the models of interest

for taskind, task in enumerate(tasks):
    gammas = np.zeros(4, latent_rank, n_features))    # N chains * Rank * N Features
    for chain in [1,2,3,4]:
        temp_filename = os.path.join(results_path, f'{task}_{fc_metric}_{freq}_chain{chain}.pkl')
        with open(temp_filename, 'rb') as f:
            results = pickle.load(f)
        burnin = n_iter // 2
        divisor = np.array(results['Gammas'][burnin+1:,:,:]).shape[0]
        gamma = np.mean(results['Gammas'][burnin+1:,:,:], axis = 0)
        scaled_gamma = np.zeros((gamma.shape[0], gamma.shape[1]))
        for j in range(burnin+1, n_iter+1):
            temp_gamma = results['Gammas'][j,:,:] / np.std(results['Gammas'][j,:,:], axis = 1).reshape(10,1)
            scaled_gamma = scaled_gamma + temp_gamma
        scaled_gamma_final = scaled_gamma / divisor
        gammas[chain-1, :, :] = scaled_gamma_final
    if fc_metric == '' and freq == '':    
        np.save(f"../../../../gamma_mats/{tasks[taskind]}_spectra_gammascaled.npy", gammas)
    else:
        np.save(f"../../../../gamma_mats/{tasks[taskind]}_{fc_metric}_{freq}_gammascaled.npy", gammas)