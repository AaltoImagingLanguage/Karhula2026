# Karhula2026
This repository contains code utilized in Karhula et al. (2026). Machine learning on magnetoencephalography data yields generalizable low-dimensional neural fingerprints that distinguish individuals across task conditions.

## statistic:
Scripts are mostly modified from code (https://github.com/AaltoImagingLanguage/Haakana2023) shared along with Haakana et al. (2024) publication (https://doi.org/10.1111/ejn.16292)
- source_connectivity: Source localization and functional connectivity metric computation from MEG data
- source_spectra: Source localization and power spectral density computation from MEG data
- create_trials: Creates non-overlapping four-second trials with 2s real data padding 

## brrr: 
Scripts for running latent-noise Bayesian Reduced Rank Regression (lnBRRR), computation and visualization of subject identification accuracies, similarity analysis of model weights, and brain-level visualization of model weights
- brrr/model/lnbrrr-env.yml contains the environment utilized for running the lnBRRR model code
- brrr/model/model.py, brrr/model/convergence_test.py, brrr/model/utilities/convergence.py, and brrr/model/utilities/io.py are from the repository with lnBRRR model implementation code (https://github.com/anttoniojanpera/ln-BRRR)

brrr/run_brrr:
Three folders (cross_validation_brrr, low_n_brrr, similarity_test_brrr) for different modeling scenarios described in the respective article that contain scripts for running lnBRRR with functional connectivity and power spectral density values. As snakemake was utilized in running the model, running the model script requires four parts that:
 - *.yaml file containing the config values for snakemake
 - *snake.py file containing the snakemake code
 - run_*_brrr.py file containing the model running code
 - *.sh file for running the model code in Linux system

brrr/brrr_results/brrr_accuracy:
- brrr_accuracy_benchmark: Benchmark of lnBRRR, PCA, LDA, and full data
- brrr_accuracy_for_plotting: Compute and collect accuracies for plotting
- brrr_crosscondition_accuracy: Compute and collect cross-condition accuracy for plotting
- brrr_low_n_accuracy: Compute and collect accuracy for low-N conditions and computing random accuracy bootstrap
- plot_accuracies: Plot the collected accuracies
- plot_low_n_accuracies: Plot collected low-N accuracies

brrr/brrr_results/brrr_similarity:
- similarity_test: Scales weight matrices and computes cosine similarity of model component weights between two models before and after Orthogonal Procrustes Analysis

brrr/brrr_results/brrr_brainlevel_visualization:
- precompute_gammamatrices: Scales model weight matrices for visualization
- aal_atlas_visualization: Computes average weights within each selected region of interest (ROI), and visualizes the weights according to AAL atlas. Also contains a script for visualizing the AAL atlas ROIs involved

## utility_files: 
Files that contain subject IDs used for the data splits and ROI indices for the selection of data from the specific ROIs utilized in the respective publication