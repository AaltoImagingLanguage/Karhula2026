import sys
sys.path.append('../../model')
import os
import pickle
import numpy as np
import pandas as pd
from scipy import stats
from load_data import load_data
from compute_accuracy import compute_accuracy

"""
Compute and collect lnBRRR accuracies for low N models.
Compute the random accuracy and empirical p-value for the lnBRRR accuracies wrt the random accuracies. 
- Note that multiple comparisons correction needs to be computed jointly for p-values from connectivity and spectra,
  which is not computed in this code.
    - For Benjamini-Hochberg correction use: scipy.stats.false_discovery_control(pvalue_variable, method='bh')
"""

rng = np.random.default_rng()
rank = 10
combinations = [1,2] # Two groups of N=43 and N=44
iter = 1000

comp_type = 1   #0: functional connectivity (PLV), 1: power spectral density

meas_ids_og = [3,4]

fc_metric = 'plv'
freq = 'gamma'

train_n = [20,25,30,35,44]

results_path = "../../../../model_output/"

# Load cortical ROI indices
roi_ind = np.loadtxt("../../../utility_files/goodind_conn.txt", dtype="int", delimiter=" ")
roi_ind = roi_ind - 1

if comp_type == 0:
    df = pd.DataFrame(columns=['N', 'Train_acc_inverse', 'Test_acc_inverse', 'Train_acc_lat', 'Test_acc_lat', 'Rnd_train_q95_inv', 'Rnd_test_q95_inv', 'Rnd_train_q95', 'Rnd_test_q95', 'Train_inv_p', 'Test_inv_p', 'Train_lat_p', 'Test_lat_p'])
    for n in train_n:
        for c_ind, combo in enumerate(combinations):
            
            #Load train subject ids and data
            train_sub = []
            subjs = np.loadtxt(f"../../../utility_files/grp{combo}.txt", dtype="str", delimiter=" ")
            train_ids = subjs.tolist()
            
            if combo == 1:
                test_combo = 2
                if n != 44: 
                    train_ids = train_ids[0:n]
   
            elif combo == 2:
                test_combo = 1
                if n != 44: 
                    train_ids = train_ids[0:n]

            test_ids = np.loadtxt(f"../../../utility_files/grp{test_combo}.txt", dtype="int", delimiter=" ")
            test_ids = test_ids.tolist()
            
            datafolder = f"../../../../statistics/conn/{fc_metric}/{freq}/"
            
            model_file = os.path.join(results_path, f'n_{n}_group{combo}_plv_{freq}_chain1.pkl') # For one chain only to reduce computational cost of random accuracy computation!
            
            # Load the resulting model
            with open(model_file, 'rb') as f:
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
            
            # Compute lnBRRR identification accuracies 
            train_inv = compute_accuracy(Ymat_train @ np.linalg.pinv(scaled_gamma_final), len(train_ids), 'cosine_dist')
            test_inv = compute_accuracy(Ymat_test @ np.linalg.pinv(scaled_gamma_final), len(test_ids), 'cosine_dist')
            
            random_acc = np.zeros((500,1)).reshape(500,1)
            
            # Compute the random accuracy for empirical p-value computation
            for irandom in range(0,500):
                scaled_gamma_fin = np.zeros((rank, 1891))
                for icomp in range(0,rank):
                    scaled_gamma_fin[icomp, :] = np.random.choice(scaled_gamma_final[icomp,:], 1891, replace=True)
                
                random_acc[irandom, 0] = compute_accuracy(Ymat_test @ np.linalg.pinv(scaled_gamma_fin), len(test_ids), 'cosine_dist')
            
            # Compute the empirical p-value            
            p_invtest = (np.sum(test_inv <= random_acc[:,0]) + 1) / (500 + 1)
            
            row = pd.DataFrame([{'N': n, 'Train_acc_inverse': train_inv, 'Test_acc_inverse': test_inv,  
                                'Rnd_test_q95_inv': np.quantile(random_acc[:,0], 0.95), 'Test_inv_p': p_invtest}])

            df = pd.concat([df, row], ignore_index=True)
    
    df.to_csv('../../../../accuracies/plv_gamma_lown_bootstrap.csv', index=False)

elif comp_type == 1:
    rank = 10
    # Load cortical ROI indices
    roi_ind = np.loadtxt("../../../utility_files/selected_ind_spec.txt", dtype="int", delimiter=" ")
    roi_ind = roi_ind - 1
    results_path = "../../../../model_output/"
    combinations = [1,2]
    train_n = [20, 25, 30, 35, 44]
    df = pd.DataFrame(columns=['N', 'Train_acc_inverse', 'Test_acc_inverse', 'Train_acc_lat', 'Test_acc_lat', 'Rnd_train_q95_inv', 'Rnd_test_q95_inv', 'Rnd_train_q95', 'Rnd_test_q95', 'Train_inv_p', 'Test_inv_p', 'Train_lat_p', 'Test_lat_p'])
    for n in train_n:
        for c_ind, combo in enumerate(combinations):
            
            # Load train subject ids and data
            train_sub = []
            subjs = np.loadtxt(f"../../../utility_files/grp{combo}.txt", dtype="str", delimiter=" ")
            train_ids = subjs.tolist()
            
            if combo == 1:
                test_combo = 2
                if n != 44: 
                    train_ids = train_ids[0:n]
   
            elif combo == 2:
                test_combo = 1
                if n != 44: 
                    train_ids = train_ids[0:n]

            test_ids = np.loadtxt(f"../../../utility_files/grp{test_combo}.txt", dtype="int", delimiter=" ")
            test_ids = test_ids.tolist()
            
            datafolder = "../../../../statistics/spec/"

            filu = os.path.join(results_path, f'n{n}_group{combo}_spectra_chain1.pkl')

            # Load the resulting model
            with open(filu, 'rb') as f:
                results = pickle.load(f)
            
            burnin = iter // 2
            
            divisor = np.array(results['Gammas'][burnin+1:,:,:]).shape[0]
            gamma = np.mean(results['Gammas'][burnin+1:,:,:], axis = 0)
            
            # Compute mean scaled gamma matrix over iterations
            scaled_gamma = np.zeros((gamma.shape[0], gamma.shape[1]))
            for j in range(burnin+1, iter+1):
                temp_gamma = results['Gammas'][j,:,:] / np.std(results['Gammas'][j,:,:], axis = 1).reshape(rank,1)
                scaled_gamma = scaled_gamma + temp_gamma
            scaled_gamma_final = scaled_gamma / divisor
                
            Ymat_train = load_data(subj_ids=train_ids, datafolder=datafolder, meas_ids=meas_ids, conn=False)
            Ymat_train = Ymat_train[:,roi_ind]
            
            Ymat_test = load_data(subj_ids=test_ids, datafolder=datafolder, meas_ids=meas_ids, conn=False)
            Ymat_test = Ymat_test[:,roi_ind]
            
            train_inv = compute_accuracy(Ymat_train @ np.linalg.pinv(scaled_gamma_final), len(train_ids), 'cosine_dist')
            test_inv = compute_accuracy(Ymat_test @ np.linalg.pinv(scaled_gamma_final), len(test_ids), 'cosine_dist')
            
            random_acc = np.zeros((500,1)).reshape(500,1)
            
            # Compute the random accuracy for empirical p-value computation
            for irandom in range(0,500):
                scaled_gamma_fin = np.zeros((rank, 1302))
                for icomp in range(0,rank):
                    scaled_gamma_fin[icomp, :] = np.random.choice(scaled_gamma_final[icomp,:], 1302, replace=True)
                
                random_acc[irandom, 0] = compute_accuracy(Ymat_test @ np.linalg.pinv(scaled_gamma_fin), len(test_ids), 'cosine_dist')
            
            # Compute the empirical p-value
            p_invtest = (np.sum(test_inv <= random_acc[:,0]) + 1) / (500 + 1)
            
            row = pd.DataFrame([{'N': n, 'Train_acc_inverse': train_inv, 'Test_acc_inverse': test_inv,
                                'Rnd_test_q95_inv': np.quantile(random_acc[:,0], 0.95), 'Test_inv_p': p_invtest}])

            df = pd.concat([df, row], ignore_index=True)
    
    df.to_csv(f'../../../../accuracies/spectra_lown_bootstrap.csv', index=False)