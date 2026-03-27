import sys
import os
sys.path.append('../../model')
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import pickle
import scipy
from load_data import load_data
from latent_posterior_sampling import latent_posterior_parameters
from sklearn.metrics.pairwise import cosine_similarity

"""
Computes mean scaled gamma matrices over iterations and the cosine similarities for these matrices before and after
Orthogonal Procrustes analysis.
"""

### Define here the models that are compared
# Load cortical ROI indices. if spectra models are compared, use selected_ind_spec.txt
roi_ind = np.loadtxt("../../../utility_files/utility_files/selected_ind_conn.txt", dtype="int", delimiter=" ")
roi_ind = roi_ind - 1

tasks = ['rest', 'wm', 'story', 'math']
freq = '_gamma'   # leave empty ('') if power spectra is used
metric = 'plv'   # 'spectra' if power spectra is used
n_features = 1891   # 1891 when functional connectivity with the selected ROIs is used, 1302 when PSD with the selected ROIs and frequency bins from Leppäaho et al. (2019) are used
latent_rank = 10
n_iter = 1000
results_path = "../../../../model_output/"  # change according to the models of interest
gammas = np.zeros((len(tasks), latent_rank, n_features))    # N task * Rank * N Features

for taskind, task in enumerate(tasks): 
    temp_filename = os.path.join(results_path, f'n68_{task}_{metric}{freq}_chain1.pkl') # only one chain per model used to save computational resources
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
    gammas[taskind, :, :] = scaled_gamma_final
    

labels = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10']
set_percentile = 99.9

# Create a colormap based on the thresholds set for similarity (below 0.68 nothing, below 0.85 tendency, 
# below 0.95 quite similar, above 0.95 practically same)
cmap = plt.get_cmap('viridis').resampled(200)
newcolors = cmap(np.linspace(0, 1, 200))

cmap = plt.get_cmap('cividis').resampled(8)
dark_color = cmap(7)
mid_color = cmap(6)
light_color = cmap(2)
lighter_color = cmap(0)

newcolors[:167, :] = lighter_color
newcolors[167:184, :] = light_color
newcolors[184:194, :] = mid_color
newcolors[194:, :] = dark_color
newcmp = ListedColormap(newcolors)

# Compute pre-Procrustes similarities
diags = np.zeros((12, 10))
ind = 0
ind2 = 0
for i in range(0,4):
    for j in range(0,4):
        mat1 = gammas[i, :, :].T
        mat2 = gammas[j, :, :].T
        Q1, _ = np.linalg.qr(mat1, mode = 'reduced')
        Q2, _ = np.linalg.qr(mat2, mode = 'reduced')
        cormat = cosine_similarity(Q1.T, Q2.T)
        if i != j:
            diags[ind2, :] = np.diag(cormat)
            ind2 += 1
        print(f"Diagonal for {i} and {j}: {np.round(np.diag(cormat),2)}")
        ind += 1

fig, ax = plt.subplots()
im = ax.imshow(diags, vmin=-1, vmax=1, cmap=newcmp)
ax.set_xticks(range(10), labels=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
ax.set_yticks(range(12), labels=['RS-WM', 'RS-Story', 'RS-Math', 'WM-RS', 'WM-Story', 'WM-Math', 'Story-RS',
                                'Story-WM', 'Story-Math', 'Math-RS', 'Math-WM', 'Math-Story'])
fig.colorbar(im, ax=ax, ticks=[-1, 0.68, 0.85, 0.95])
plt.savefig(f'../../../../plots/{metric}{freq}_between_groups_orthogonal_precorrelations.pdf', format='pdf')

# Compute post-Procrustes similarities
diags = np.zeros((12, 10))
ind = 0
ind2 = 0
for i in range(0,4):        # loop over 4 task conditions
    for j in range(0,4):    # loop over 4 task conditions
        if i == j:
            mat1 = gammas[i, :, :].T
            mat2 = gammas[j, :, :].T
            Q1, _ = np.linalg.qr(mat1, mode = 'reduced')
            ogQ2, _ = np.linalg.qr(mat2, mode = 'reduced')
            
            postcor_noperm = cosine_similarity(Q1.T, ogQ2.T)
            
            meancor = np.zeros((1001,10,10))
        
            for k in range(0,1001):
                Q2 = np.copy(ogQ2)
                for t in range(0,10):
                    np.random.shuffle(Q2[:,t])
                postcor_ortho = cosine_similarity(Q1.T, Q2.T)
                meancor[k,:,:] = postcor_ortho

            corrected_corr = np.where(postcor_noperm > np.percentile(meancor, set_percentile, axis=0), postcor_noperm, 0)
            ind += 1
        else:
            mat1 = gammas[i, freq, 0, :, :].T
            mat2 = gammas[j, freq, 0, :, :].T
            Q1, _ = np.linalg.qr(mat1, mode = 'reduced')
            ogQ2, _ = np.linalg.qr(mat2, mode = 'reduced')
            
            eigenit,_ = np.linalg.eig((Q1.conj().T @ ogQ2).conj().T @ (Q1.conj().T @ ogQ2))
            # These confirm uniqueness of the Procrustes solution; Eigenvalues need to be non-zero and unique
            print(f"Number of unique eigenvalues (out of 10) of S'S for orthogonal basis: {np.unique(eigenit).shape[0]}/{latent_rank}") 
            print(f"Number of non-zero eigenvalues (out of 10) of S'S for orthogonal basis: {np.sum(eigenit != 0)}/{latent_rank}")
            
            R_ortho, _ = scipy.linalg.orthogonal_procrustes(ogQ2, Q1)
            print(f"Determinant of rotation matrix for orthogonal basis: {np.round(np.linalg.det(R_ortho), decimals=0)}")
            
            postcor_noperm = cosine_similarity(Q1.T, (ogQ2 @ R_ortho).T)
            meancor = np.zeros((1001,10,10))
        
            for k in range(0,1001):
                Q2 = np.copy(ogQ2)
                for t in range(0,10):
                    np.random.shuffle(Q2[:,t])
                R_ortho, _ = scipy.linalg.orthogonal_procrustes(Q2, Q1)
                postcor_ortho = cosine_similarity(Q1.T, (Q2 @ R_ortho).T)
                meancor[k,:,:] = postcor_ortho

            corrected_corr = np.where(postcor_noperm > np.percentile(meancor, set_percentile, axis=0), postcor_noperm, 0)
            
            diags[ind2, :] = np.diag(corrected_corr)
            ind2 += 1
            
            print(f"Mean and median for {i} and {j}: {np.mean(np.diag(corrected_corr))} & {np.median(np.diag(corrected_corr))}")

            ind += 1

fig, ax = plt.subplots()
im = ax.imshow(diags, vmin=-1, vmax=1, cmap=newcmp)
ax.set_xticks(range(10), labels=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
ax.set_yticks(range(12), labels=['RS-WM', 'RS-Story', 'RS-Math', 'WM-RS', 'WM-Story', 'WM-Math', 'Story-RS', 'Story-WM', 
                                'Story-Math', 'Math-RS', 'Math-WM', 'Math-Story'])
fig.colorbar(im, ax=ax, ticks=[-1, 0.68, 0.85, 0.95])
plt.savefig(f'../../../../plots/{metric}{freq}_q{set_percentile}_corrected_between_groups_orthogonal_postcorrelations.pdf', format='pdf')

    
    