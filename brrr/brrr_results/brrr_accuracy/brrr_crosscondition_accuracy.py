import sys
sys.path.append('../../model')
import os
import pickle
import numpy as np
import pandas as pd
from load_data import load_data
from compute_accuracy import compute_accuracy

"""
Compute and collect lnBRRR cross-condition accuracies for plotting.
"""

combinations = [1,2,3,4,5]
iter = 1000

data_type = 1   ### 0 = 'connectivity' ; 1 = 'spectra' 

meas_condition = 'rest_'   # ('rest_' / 'wm_' / 'story_' / 'math_')
meas_ids_og = [3,4]   # (rest (3,4); wm (6,7); story (8,9); math (10,11))

all_conditions = ['rest_', 'wm_', 'story_', 'math_']

fc_metric = 'plv'
freqs = ['delta', 'theta', 'alpha', 'beta_low', 'beta_high', 'gamma']


if data_type == 0:
    results_path = "../../../../model_ouput"
    
    # Load cortical ROI indices
    roi_ind = np.loadtxt("../../../utility_files/selected_ind_conn.txt", dtype="int", delimiter=" ")
    roi_ind = roi_ind - 1
    
    res_mat = np.zeros((24, 10))
    
    # Load the results and samples
    row_ind = 0
    for freq in freqs:
        for cond in all_conditions:
            ind1 = 0
            ind2 = 5
            for c_ind, combo in enumerate(combinations):
        
                cv_fold = combo
                cv_folds = [1,2,3,4,5]
                cv_folds.remove(cv_fold)
                
                # Load train subject ids and data
                train_ids = []
                for fold in cv_folds:
                    subjs = np.loadtxt(f"../../../utility_files/cv{fold}.txt", dtype="str", delimiter=" ")
                    subjs = subjs.tolist()
                    train_ids = train_ids + subjs
                
                # Load test subject ids and data
                test_ids = np.loadtxt(f"../../../utility_files/cv{cv_fold}.txt", dtype="int", delimiter=" ")
                test_ids = test_ids.tolist()
                
                datafolder = f"../../../../statistics/conn/{fc_metric}/{freq}/"
                
                for chain in [1,2,3,4]:
                    result_file = os.path.join(results_path, f'{cond}{fc_metric}_' + str(freq) + '_fold' + str(combo) + f'_chain{chain}.pkl')
                    # Load the resulting model
                    with open(result_file, 'rb') as f:
                        results = pickle.load(f)
                    
                    burnin = iter // 2
                    
                    divisor = np.array(results['Gammas'][burnin+1:,:,:]).shape[0]
                    gamma = np.mean(results['Gammas'][burnin+1:,:,:], axis = 0)
                    
                    # Compute mean scaled gamma matrix over iterations
                    scaled_gamma = np.zeros((gamma.shape[0], gamma.shape[1]))
                    for j in range(burnin+1, iter+1):
                        temp_gamma = results['Gammas'][j,:,:] / np.std(results['Gammas'][j,:,:], axis = 1).reshape(10,1)
                        scaled_gamma = scaled_gamma + temp_gamma
                    scaled_gamma_final = scaled_gamma / divisor
                                            
                    Ymat_train = load_data(subj_ids=train_ids, datafolder=datafolder, meas_ids=meas_ids)
                    Ymat_train = Ymat_train[:,roi_ind]
                    
                    Ymat_test = load_data(subj_ids=test_ids, datafolder=datafolder, meas_ids=meas_ids)
                    Ymat_test = Ymat_test[:,roi_ind]
                    
                    # Training accuracy sample
                    Z_train = Ymat_train @ np.linalg.pinv(scaled_gamma_final)
                    train_acc = compute_accuracy(Z_train, len(train_ids), 'cosine_dist')
                    res_mat[row_ind, ind1] += train_acc/4
    
                    # Test accuracy sample
                    Z_test = Ymat_test @ np.linalg.pinv(scaled_gamma_final)
                    test_acc = compute_accuracy(Z_test_scaled, len(test_ids), 'cosine_dist')
                    res_mat[row_ind, ind2] += test_acc/4
                    
                print(f"{freq}-band training accuracy for training set: {res_mat[row_ind, ind1]}")
                print(f"{freq}-band test accuracy for test set: {res_mat[row_ind, ind2]}")
                    
                ind1 += 1
                ind2 += 1
            row_ind += 1
    np.savetxt(f"../../../../accuracies/{meas_condition}{fc_metric}_crossacc.csv", res_mat, delimiter = ',')
    
elif data_type == 1:
    results_path = "../../../../model_output/"
    
    # Load cortical ROI indices
    roi_ind = np.loadtxt("../../../utility_files/selected_ind_spec.txt", dtype="int", delimiter=" ")
    roi_ind = roi_ind - 1
    
    res_mat = np.zeros((4, 10))

    # Load the results and samples
    row_ind = 0
    for cond in all_conditions:
        ind1 = 0
        ind2 = 5
        for c_ind, combo in enumerate(combinations):
    
            cv_fold = combo
            cv_folds = [1,2,3,4,5]
            cv_folds.remove(cv_fold)
            
            # Load train subject ids and data
            train_ids = []
            for fold in cv_folds:
                subjs = np.loadtxt(f"../../../utility_files/cv{fold}.txt", dtype="str", delimiter=" ")
                subjs = subjs.tolist()
                train_ids = train_ids + subjs
            
            # Load test subject ids and data
            test_ids = np.loadtxt(f"../../../utility_files/cv{cv_fold}.txt", dtype="int", delimiter=" ")
            test_ids = test_ids.tolist()
            
            datafolder = f"../../../../statistics/spec/"
            
            for chain in [1,2,3,4]:
            
                result_file = os.path.join(results_path, f'{cond}spectra_fold' + str(combo) + f'_chain{chain}.pkl')
                # Load the resulting model
                with open(result_file, 'rb') as f:
                    results = pickle.load(f)
                
                burnin = iter // 2
                divisor = np.array(results['Gammas'][burnin+1:,:,:]).shape[0]
                gamma = np.mean(results['Gammas'][burnin+1:,:,:], axis = 0)
                
                # Compute mean scaled gamma matrix over iterations
                scaled_gamma = np.zeros((gamma.shape[0], gamma.shape[1]))
                for j in range(burnin+1, iter+1):
                    temp_gamma = results['Gammas'][j,:,:] / np.std(results['Gammas'][j,:,:], axis = 1).reshape(10,1)
                    scaled_gamma = scaled_gamma + temp_gamma
                scaled_gamma_final = scaled_gamma / divisor
                
                Ymat_train = load_data(subj_ids=train_ids, datafolder=datafolder, meas_ids=meas_ids, conn=False)
                Ymat_train = Ymat_train[:,roi_ind]
                
                Ymat_test = load_data(subj_ids=test_ids, datafolder=datafolder, meas_ids=meas_ids, conn=False)
                Ymat_test = Ymat_test[:,roi_ind]
                
                # Training accuracy sample
                Z_train = Ymat_train @ np.linalg.pinv(scaled_gamma_final)
                train_acc = compute_accuracy(Z_train, len(train_ids), 'cosine_dist')
                res_mat[row_ind, ind1] += train_acc/4
    
                # Test accuracy sample
                Z_test = Ymat_test @ np.linalg.pinv(scaled_gamma_final)
                test_acc = compute_accuracy(Z_test, len(test_ids), 'cosine_dist')
                res_mat[row_ind, ind2] += test_acc/4
                
            print(f"Spectra training accuracy for training set: {res_mat[0, ind1]}")
            print(f"Spectra test accuracy for test set: {res_mat[0, ind2]}")
                
            ind1 += 1
            ind2 += 1
        row_ind += 1
    np.savetxt(f"../../../../accuracies/{meas_condition}spectra_crossacc.csv", res_mat, delimiter = ',')

