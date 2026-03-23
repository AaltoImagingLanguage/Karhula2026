import sys
import os
import pickle
import numpy as np
import pandas as pd
from load_data import load_data
from compute_accuracy import compute_accuracy

"""
Compute and collect lnBRRR accuracies for plotting.
"""

# Set number of iterations used for running the model, and possible cv-folds and groups
iters = 1000
folds = [1,2,3,4,5]
chains = [1,2,3,4]

# Set data type
data_type = 0   ### 0 = 'connectivity' ; 1 = 'spectra' 

# Set the measurements used for training lnBRRR
meas_ids = [3,4]   # (rest (3,4); wm (6,7); story (8,9); math (10,11))
meas_cond = 'rest'

# If connectivity selected enter the connectivity metric and frequency bands
fc_metric = 'plv'   # Options: 'plv', 'iplv', 'aec', 'plm'
freq_bands = ['delta', 'theta', 'alpha', 'beta_low', 'beta_high', 'gamma']

# Path to model output
results_path = "../../../../model_output/"

if data_type == 0:
    # Load cortical ROI indices (Excludes cerebellum, deep nuclei, and some ROIs near the eyes)
    roi_ind = np.loadtxt("../../../utility_files/selected_ind_conn.txt", dtype="int", delimiter=" ")
    roi_ind = roi_ind - 1
    
    # Create matrix for accuracies
    res_mat = np.zeros((len(freq_bands), 2*len(folds)))
    # Load the results and samples
    for f_ind, freq in enumerate(freq_bands):
        ind1 = 0
        ind2 = 5
        for fold in folds:
            # Exclude the test fold before loading subject IDs
            cv_fold = fold
            cv_folds = [1,2,3,4,5]
            cv_folds.remove(cv_fold)
            
            # Load train subject ids and data
            train_ids = []
            for ifold in cv_folds:
                subjs = np.loadtxt(f"../../../utility_files/cv{ifold}.txt", dtype="str", delimiter=" ")
                train_ids = train_ids + subjs.tolist()
                    
            # Load test subject ids and data
            test_ids = np.loadtxt(f"../../../utility_files/cv{cv_fold}.txt", dtype="int", delimiter=" ")
            test_ids = test_ids.tolist()
            
            # Set data directory of connectivity estimates
            datafolder = f"../../../../statistics/conn/{fc_metric}/{freq}/"
            
            for chain in chains:
                result_file = os.path.join(results_path, str(freq) + '_fold' + str(fold) + f'_chain{chain}.pkl')
                # Load the resulting model
                with open(result_file, 'rb') as f:
                    results = pickle.load(f)
                
                burnin = iters // 2
                divisor = np.array(results['Gammas'][burnin+1:,:,:]).shape[0]
                
                # Get gamma matrix point estimates from lnBRRR posterior sample
                gamma = np.mean(results['Gammas'][burnin+1:,:,:], axis = 0)
                
                # Compute mean scaled gamma matrix over iterations
                scaled_gamma = np.zeros((gamma.shape[0], gamma.shape[1]))
                for j in range(burnin+1, iters+1):
                    temp_gamma = results['Gammas'][j,:,:] / np.std(results['Gammas'][j,:,:], axis = 1).reshape(10,1)
                    scaled_gamma = scaled_gamma + temp_gamma
                scaled_gamma_final = scaled_gamma / divisor
                
                # Load training and test data
                Ymat_train = load_data(subj_ids=train_ids, datafolder=datafolder, meas_ids=meas_ids)
                Ymat_train = Ymat_train[:,roi_ind]
                
                Ymat_test = load_data(subj_ids=test_ids, datafolder=datafolder, meas_ids=meas_ids)
                Ymat_test = Ymat_test[:,roi_ind]
                
                # Training accuracy sample
                Z_train = Ymat_train @ np.linalg.pinv(scaled_gamma_final)
                train_acc = compute_accuracy(Z_train, len(train_ids), 'cosine_dist')
                res_mat[f_ind, ind1] += train_acc/4

                # Test accuracy sample
                Z_test = Ymat_test @ np.linalg.pinv(scaled_gamma_final)
                test_acc = compute_accuracy(Z_test, len(test_ids), 'cosine_dist')
                res_mat[f_ind, ind2] += test_acc/4
                    
            ind1 += 1
            ind2 += 1
    np.savetxt(f"../../../../accuracies/{fc_metric}_accuracies.csv", res_mat, delimiter = ',')

elif data_type == 1:
    # Load cortical ROI indices
    roi_ind = np.loadtxt("../../../utility_files/selected_ind_spec.txt", dtype="int", delimiter=" ")
    roi_ind = roi_ind - 1
    
    res_mat = np.zeros((1, 2*len(folds))).reshape(1,2*len(folds))
    # Load the results and samples
    ind1 = 0
    ind2 = 5
    for fold in folds:

        cv_fold = fold
        cv_folds = [1,2,3,4,5]
        cv_folds.remove(cv_fold)
        
        # Load train subject ids and data
        train_ids = []
        for ifold in cv_folds:
            subjs = np.loadtxt(f"../../../utility_files/cv{ifold}.txt", dtype="str", delimiter=" ")
            train_ids = train_ids + subjs.tolist()
        
        # Load test subject ids and data
        test_ids = np.loadtxt(f"../../../utility_files/cv{cv_fold}.txt", dtype="int", delimiter=" ")
        test_ids = test_ids.tolist()
        
        datafolder = f"../../../../statistics/spec/"
        
        for chain in chains:
            result_file = os.path.join(results_path, f'spectra_fold' + str(combo) + f'_chain{chain}.pkl')
            # Load the resulting model
            with open(result_file, 'rb') as f:
                results = pickle.load(f)
            
            burnin = iters // 2
            divisor = np.array(results['Gammas'][burnin+1:,:,:]).shape[0]
            
            # Compute mean scaled gamma matrix over iterations
            gamma = np.mean(results['Gammas'][burnin+1:,:,:], axis = 0)
            scaled_gamma = np.zeros((gamma.shape[0], gamma.shape[1]))
            for j in range(burnin+1, iters+1):
                temp_gamma = results['Gammas'][j,:,:] / np.std(results['Gammas'][j,:,:], axis = 1).reshape(10,1)
                scaled_gamma = scaled_gamma + temp_gamma
            scaled_gamma_final = scaled_gamma / divisor
            
            # Load training and test sets   
            Ymat_train = load_data(subj_ids=train_ids, datafolder=datafolder, meas_ids=meas_ids, conn=False)
            Ymat_train = Ymat_train[:,roi_ind]
            
            Ymat_test = load_data(subj_ids=test_ids, datafolder=datafolder, meas_ids=meas_ids, conn=False)
            Ymat_test = Ymat_test[:,roi_ind]
            
            # Training accuracy sample
            Z_train = Ymat_train @ np.linalg.pinv(scaled_gamma_final)
            train_acc = compute_accuracy(Z_train, len(train_ids), 'cosine_dist')
            res_mat[0, ind1] += train_acc/4

            # Test accuracy sample
            Z_test = Ymat_test @ np.linalg.pinv(scaled_gamma_final)
            test_acc = compute_accuracy(Z_test, len(test_ids), 'cosine_dist')
            res_mat[0, ind2] += test_acc/4
            
        ind1 += 1
        ind2 += 1 
    np.savetxt(f"../../../../accuracies/spectra_accuracies.csv", res_mat, delimiter = ',')
    