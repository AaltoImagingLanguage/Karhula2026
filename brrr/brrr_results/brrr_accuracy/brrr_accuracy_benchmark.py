import sys
sys.path.append('../../model')
import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import sem
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from load_data import load_data
from compute_accuracy import compute_accuracy

"""
Compute and output subject identification accuracies based on cosine distances in low-dimensional space (created with PCA, LDA, and lnBRRR) and full-dimensional data
- for full data, Pearson's correlation is also used
- for connectivity training data, LDA decision function is also utilized for identification
"""

combinations = [1,2,3,4,5]
iter = 1000

data_type = 0   ### 0 = 'connectivity' ; 1 = 'spectra' 

meas_condition = ''   # 'rest_' / 'wm_' / 'story_' / 'math_'
meas_ids_og = [3,4]   # rest (3,4); wm (6,7); story (8,9); math (10,11)

fc_metric = 'plv'
freqs = ['delta', 'theta', 'alpha', 'beta_low', 'beta_high', 'gamma']

if data_type == 0:
    results_path = "../../../../model_output/"
    
    # Load cortical ROI indices
    roi_ind = np.loadtxt("../../../utility_files/selected_ind_conn.txt", dtype="int", delimiter=" ")
    roi_ind = roi_ind - 1
    
    for f_ind, freq in enumerate(freqs):
        train_res = np.zeros((5, 5))
        lda_decision_function_train_res = np.zeros((5,1)).reshape(5,1) # For LDA decision function identification with connectivity training data!
        test_res = np.zeros((5, 5))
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
            
            # Load connectivity data
            Ymat_train = load_data(subj_ids=train_ids, datafolder=datafolder, meas_ids=meas_ids_og)
            Ymat_train = Ymat_train[:,roi_ind]
            Ymat_test = load_data(subj_ids=test_ids, datafolder=datafolder, meas_ids=meas_ids_og)
            Ymat_test = Ymat_test[:,roi_ind]
            
            # Fit PCA and LDA, and compute accuracies for PCA, LDA, and full-dim. data
            lda = LinearDiscriminantAnalysis(n_components=10)
            lda.fit(Ymat_train, np.repeat(np.arange(1, len(train_ids) + 1), 2, axis=0))
            
            pca = PCA(n_components=10)
            pca.fit(Ymat_train)
            
            z_pca = pca.transform(Ymat_train)
            z_lda = lda.transform(Ymat_train)
            
            train_res[c_ind,0] = compute_accuracy(Ymat_train, len(train_ids), 'pearson')
            train_res[c_ind,1] = compute_accuracy(Ymat_train, len(train_ids), 'cosine_dist')
            train_res[c_ind,2] = compute_accuracy(z_pca, len(train_ids), 'cosine_dist')
            train_res[c_ind,3] = compute_accuracy(z_lda, len(train_ids), 'cosine_dist')
            lda_decision_function_train_res[c_ind,0] = accuracy_score(np.repeat(np.arange(1, len(train_ids) + 1), 2, axis=0), lda.predict(Ymat_train))
            
            z_pca = pca.transform(Ymat_test)
            z_lda = lda.transform(Ymat_test)
            
            test_res[c_ind,0] = compute_accuracy(Ymat_test, len(test_ids), 'pearson')
            test_res[c_ind,1] = compute_accuracy(Ymat_test, len(test_ids), 'cosine_dist')
            test_res[c_ind,2] = compute_accuracy(z_pca, len(test_ids), 'cosine_dist')
            test_res[c_ind,3] = compute_accuracy(z_lda, len(test_ids), 'cosine_dist')
            
            # Compute accuracies with lnBRRR solutions
            for chain in [1,2,3,4]:
                filu = os.path.join(results_path, f'{meas_condition}{fc_metric}_' + str(freq) + '_fold' + str(combo) + f'_chain{chain}.pkl')
                # Load the resulting model
                with open(filu, 'rb') as f:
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
                gamma_inverse = np.linalg.pinv(scaled_gamma_final)
                
                # Compute training accuracies
                z_inv = Ymat_train @ gamma_inverse
                train_res[c_ind,4] += compute_accuracy(z_inv, len(train_ids), 'cosine_dist') / 4
            
                # Compute test accuracies
                z_inv = Ymat_test @ gamma_inverse
                test_res[c_ind,4] += compute_accuracy(z_inv, len(test_ids), 'cosine_dist') / 4
                
        print(f"Mean training accuracy (SEM) for full data (Pearson's corr.) {fc_metric} {freq}: {np.mean(train_res[:, 0])} ({sem(train_res[:, 0])})")
        print(f"Mean test accuracy (SEM) for full data (Pearson's corr.) {fc_metric} {freq}: {np.mean(test_res[:, 0])} ({sem(test_res[:, 0])})", "\n")
        
        print(f"Mean training accuracy (SEM) for full data (cosine similarity) {fc_metric} {freq}: {np.mean(train_res[:, 1])} ({sem(train_res[:, 1])})")
        print(f"Mean test accuracy (SEM) for full data (cosine similarity) {fc_metric} {freq}: {np.mean(test_res[:, 1])} ({sem(test_res[:, 1])})", "\n")
        
        print(f"Mean training accuracy (SEM) for PCA {fc_metric} {freq}: {np.mean(train_res[:, 2])} ({sem(train_res[:, 2])})")
        print(f"Mean test accuracy (SEM) for PCA {fc_metric} {freq}: {np.mean(test_res[:, 2])} ({sem(test_res[:, 2])})", "\n")
        
        print(f"Mean training accuracy (SEM) for LDA {fc_metric} {freq}: {np.mean(train_res[:, 3])} ({sem(train_res[:, 3])})")
        print(f"Mean training accuracy (SEM) for LDA decision function {fc_metric} {freq}: {np.mean(lda_decision_function_train_res[:, 0])} ({sem(lda_decision_function_train_res[:, 0])})")
        print(f"Mean test accuracy (SEM) for LDA {fc_metric} {freq}: {np.mean(test_res[:, 3])} ({sem(test_res[:, 3])})", "\n")
        
        print(f"Mean training accuracy (SEM) for inverse gamma {fc_metric} {freq}: {np.mean(train_res[:, 4])} ({sem(train_res[:, 4])})")
        print(f"Mean test accuracy (SEM) for inverse gamma {fc_metric} {freq}: {np.mean(test_res[:, 4])} ({sem(test_res[:, 4])})", "\n")
        
elif data_type == 1:
    results_path = "../../../../model_ouput"
    
    # Load cortical ROI indices
    roi_ind = np.loadtxt("../../../utility_files/selected_ind_spec.txt", dtype="int", delimiter=" ")
    roi_ind = roi_ind - 1

    train_res = np.zeros((5, 5))
    test_res = np.zeros((5, 5))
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
        
        datafolder = "../../../../statistics/spec/"
        
        # Load power spectra data
        Ymat_train = load_data(subj_ids=train_ids, datafolder=datafolder, meas_ids=meas_ids_og, conn=False)
        Ymat_train = Ymat_train[:,roi_ind]
        Ymat_test = load_data(subj_ids=test_ids, datafolder=datafolder, meas_ids=meas_ids_og, conn=False)
        Ymat_test = Ymat_test[:,roi_ind]
        
        # Fit PCA and LDA, and compute accuracies for PCA, LDA, and full-dim. data
        lda = LinearDiscriminantAnalysis(n_components=10)
        lda.fit(Ymat_train, np.repeat(np.arange(1, len(train_ids) + 1), 2, axis=0))

        pca = PCA(n_components=10)
        pca.fit(Ymat_train)
        
        z_pca = pca.transform(Ymat_train)
        z_lda = lda.transform(Ymat_train)
        
        train_res[c_ind,0] = compute_accuracy(Ymat_train, len(train_ids), 'pearson')
        train_res[c_ind,1] = compute_accuracy(Ymat_train, len(train_ids), 'cosine_dist')
        train_res[c_ind,2] = compute_accuracy(z_pca, len(train_ids), 'cosine_dist')
        train_res[c_ind,3] = compute_accuracy(z_lda, len(train_ids), 'cosine_dist')
        
        z_pca = pca.transform(Ymat_test)
        z_lda = lda.transform(Ymat_test)
        
        test_res[c_ind,0] = compute_accuracy(Ymat_test, len(test_ids), 'pearson')
        test_res[c_ind,1] = compute_accuracy(Ymat_test, len(test_ids), 'cosine_dist')
        test_res[c_ind,2] = compute_accuracy(z_pca, len(test_ids), 'cosine_dist')
        test_res[c_ind,3] = compute_accuracy(z_lda, len(test_ids), 'cosine_dist')
        
        # Compute accuracies with lnBRRR solutions
        for chain in [1,2,3,4]:
            filu = os.path.join(results_path, f'{meas_condition}' + 'spectra_fold' + str(combo) + f'_chain{chain}.pkl')
            # Load the resulting model
            with open(filu, 'rb') as f:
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
            gamma_inverse = np.linalg.pinv(scaled_gamma_final)
            
            # Compute training accuracies
            z_inv = Ymat_train @ gamma_inverse
            train_res[c_ind,4] += compute_accuracy(z_inv, len(train_ids), 'cosine_dist') / 4
            
            # Compute test accuracies
            z_inv = Ymat_test @ gamma_inverse            
            test_res[c_ind,4] += compute_accuracy(z_inv, len(test_ids), 'cosine_dist') / 4
        
    print(f"Mean training accuracy (SEM) for full data (Pearson's corr.) power spectra: {np.mean(train_res[:, 0])} ({sem(train_res[:, 0])})")
    print(f"Mean test accuracy (SEM) for full data (Pearson's corr.) power spectra: {np.mean(test_res[:, 0])} ({sem(test_res[:, 0])})", "\n")
    
    print(f"Mean training accuracy (SEM) for full data (cosine similarity) power spectra: {np.mean(train_res[:, 1])} ({sem(train_res[:, 1])})")
    print(f"Mean test accuracy (SEM) for full data (cosine similarity) power spectra: {np.mean(test_res[:, 1])} ({sem(test_res[:, 1])})", "\n")
    
    print(f"Mean training accuracy (SEM) for PCA power spectra: {np.mean(train_res[:, 2])} ({sem(train_res[:, 2])})")
    print(f"Mean test accuracy (SEM) for PCA power spectra: {np.mean(test_res[:, 2])} ({sem(test_res[:, 2])})", "\n")
    
    print(f"Mean training accuracy (SEM) for LDA power spectra: {np.mean(train_res[:, 3])} ({sem(train_res[:, 3])})")
    print(f"Mean test accuracy (SEM) for LDA power spectra: {np.mean(test_res[:, 3])} ({sem(test_res[:, 3])})", "\n")
    
    print(f"Mean training accuracy (SEM) for inverse gamma power spectra: {np.mean(train_res[:, 4])} ({sem(train_res[:, 4])})")
    print(f"Mean test accuracy (SEM) for inverse gamma power spectra: {np.mean(test_res[:, 4])} ({sem(test_res[:, 4])})", "\n")