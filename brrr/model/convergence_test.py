import os
import argparse
import pickle

import numpy as np 
import pandas as pd

from utilities import io
from utilities.convergence import calculate_rhat



parser = argparse.ArgumentParser('lnBRRR')

parser.add_argument('--rank', type=int, default=20)
parser.add_argument('--n_burnin', type=int, default=50)
parser.add_argument('--n_chains', type=int, default=4)
parser.add_argument('--results_directory', type=str, default='/results')

args = parser.parse_args()


# Setup directory for results and logger
logger = io.get_logger(logpath=os.path.join(args.results_directory, 'convergence_logs.txt'))
logger.info('Convergence analysis results stored in: {}'.format(args.results_directory))
logger.info('Running with parameters: {}'.format(args))

# Assuming that the result files calculated with the model.py for different chains 
# are saved in paths, such as "/results/chain_1/results".
chain_paths = []
for i in range(args.n_chains):
    tmp_path = os.path.join(args.results_directory, 'chain_' + str(i+1))
    chain_paths.append(tmp_path)

result_list = []
Psi_list = []
Omega_list = []
Gamma_list = []
Gamma_local_shrinkage_list = []
deltas_list = []
variances_list = []
MSE_list = []
PTVE_list = []
training_time_list = []

# Load the results and samples
for i, chain_path in enumerate(chain_paths):
    # Fetch results file
    # Assuming that the result files calculated with the model.py for different chains 
    # are saved in paths, such as "/results/chain_1/results".
    results_file = os.path.join(chain_path, 'results')
    if not os.path.exists(results_file):
        logger.info(f"Error: Results file not found for chain {i + 1} at {results_file}!")
        continue
    with open(results_file, 'rb') as fp:
        tmp_results = pickle.load(fp)
    result_list.append(tmp_results)
    logger.info(f"Chain {i + 1}: Results file loaded.")

    # Fetch Psi samples
    tmp_psi = tmp_results.get('Psis', None)
    if tmp_psi is None:
        logger.info(f"Warning: 'Psis' not found in results for chain {i + 1}!")
    else:
        Psi_list.append(tmp_psi)
        logger.info(f"Chain {i + 1}: Psis loaded with {len(tmp_psi)} iterations.")
    
    # Fetch Omega samples
    tmp_omega = tmp_results.get('Omegas', None)
    if tmp_omega is None:
        logger.info(f"Warning: 'Omegas' not found in results for chain {i + 1}!")
    else:
        Omega_list.append(tmp_omega)
        logger.info(f"Chain {i + 1}: Omegas loaded with {len(tmp_omega)} iterations.")
    
    # Fetch Gamma samples
    tmp_gamma = tmp_results.get('Gammas', None)
    if tmp_gamma is None:
        logger.info(f"Warning: 'Gammas' not found in results for chain {i + 1}!")
    else:
        Gamma_list.append(tmp_gamma)
        logger.info(f"Chain {i + 1}: Gammas loaded with {len(tmp_gamma)} iterations.")

    # Fetch Gamma_local_shrinkage samples
    tmp_gamma_local_shrinkage = tmp_results.get('Gamma_local_shrinkages', None)
    if tmp_gamma_local_shrinkage is None:
        logger.info(f"Warning: 'Gamma_local_shrinkages' not found in results for chain {i + 1}!")
    else:
        Gamma_local_shrinkage_list.append(tmp_gamma_local_shrinkage)
        logger.info(f"Chain {i + 1}: Gamma_local_shrinkages loaded with {len(tmp_gamma_local_shrinkage)} iterations.")
    
    # Fetch delta samples
    tmp_deltas = tmp_results.get('deltas', None)
    if tmp_deltas is None:
        logger.info(f"Warning: 'deltas' not found in results for chain {i + 1}!")
    else:
        deltas_list.append(tmp_deltas)
        logger.info(f"Chain {i + 1}: deltas loaded with {len(tmp_deltas)} iterations.")

    # Fetch variance samples
    tmp_variances = tmp_results.get('variances', None)
    if tmp_variances is None:
        logger.info(f"Warning: 'variances' not found in results for chain {i + 1}!")
    else:
        variances_list.append(tmp_variances)
        logger.info(f"Chain {i + 1}: variances loaded with {len(tmp_variances)} iterations.")

    # Fetch MSEs
    tmp_mse = tmp_results.get('MSEs', None)
    if tmp_mse is None:
        logger.info(f"Warning: 'MSEs' not found in results for chain {i + 1}!")
    else:
        MSE_list.append(tmp_mse)
        logger.info(f"Chain {i + 1}: MSEs loaded with {len(tmp_mse)} iterations.")

    # Fetch PTVEs
    tmp_ptve = tmp_results.get('PTVEs', None)
    if tmp_ptve is None:
        logger.info(f"Warning: 'PTVEs' not found in results for chain {i + 1}!")
    else:
        PTVE_list.append(tmp_ptve)
        logger.info(f"Chain {i + 1}: PTVEs loaded with {len(tmp_ptve)} iterations.")

    # Fetch training times
    tmp_training_time = tmp_results.get('elapsed_time', None)
    if tmp_training_time is None:
        logger.info(f"Warning: 'elapsed_time' not found in results for chain {i + 1}!")
    else:
        training_time_list.append(tmp_training_time)
        logger.info(f"Chain {i + 1}: Training time of {tmp_training_time} loaded.")



# Calculate the R-hat and Seff values
n_burnin = args.n_burnin

# 1. Compute convergence diagnostics for Psi
if Psi_list:
    n_chains = len(Psi_list)
    if n_chains == 0:
        logger.info("Psi samples not found for convergence diagnostics!")
    else:
        n_iterations, n_rows, n_columns = Psi_list[0].shape
        logger.info(f"Psi samples shape: (iterations: {n_iterations}, rows: {n_rows}, columns: {n_columns})")

        # For each element of the Psi matrix
        psi_convergence_metrics = []

        # Loop over each element of Psi
        for r in range(n_rows):
            for c in range(n_columns):
                element_samples = []
                
                for chain in Psi_list:
                    if chain.shape[1] > r and chain.shape[2] > c:
                        # Extract samples for Psi[r,c] across iterations
                        samples = chain[:, r, c]
                        element_samples.append(samples)
                    else:
                        logger.info(f"Chain missing Psi[{r},{c}]. Skip for now.")
                        break
                
                if len(element_samples) == n_chains:
                    # Convert to 2D-array (n_chains, n_iterations)
                    element_samples_array = np.array(element_samples)
                    # Calculate R-hat value for the individual Psi elements
                    rhat = calculate_rhat(element_samples_array[:,n_burnin:])
                    # Record the result
                    psi_convergence_metrics.append({'Row': r, 'Column': c, 'Rhat': rhat})
                else:
                    logger.info(f"Incomplete samples for Psi[{r},{c}]. Skip for now.")

        if psi_convergence_metrics:
            psi_df = pd.DataFrame(psi_convergence_metrics)
            psi_rhat_values = psi_df['Rhat'].values

            logger.info(f"\nPsi R-hat statistics:")
            logger.info(f"    Mean: {np.mean(psi_rhat_values):.3f}")
            logger.info(f"    Median: {np.median(psi_rhat_values):.3f}")
            logger.info(f"    Standard deviation: {np.std(psi_rhat_values):.3f}")
            logger.info(f"    Minimum: {np.min(psi_rhat_values):.3f}")
            logger.info(f"    Maximum: {np.max(psi_rhat_values):.3f}")  

            # Save convergence diagnostics for Psi
            convergence_path_psi = os.path.join(args.results_directory, 'convergence_diagnostics_Psi.txt')
            with open(convergence_path_psi, 'w') as file:
                file.write(f"Mean: {np.mean(psi_rhat_values):.3f}\n")
                file.write(f"Median: {np.median(psi_rhat_values):.3f}\n")
                file.write(f"Standard deviation: {np.std(psi_rhat_values):.3f}\n")
                file.write(f"Minimum: {np.min(psi_rhat_values):.3f}\n")
                file.write(f"Maximum: {np.max(psi_rhat_values):.3f}\n")

            logger.info(f"Convergence diagnostics for Psi saved to {convergence_path_psi}.")
        else:
            logger.info("No valid elements of Psi matrix found for convergence diagnostics.")
else:
    logger.info("No Psi samples found for convergence diagnostics.")


# 2. Compute convergence diagnostics for Omega
if Omega_list:
    n_chains = len(Omega_list)
    if n_chains == 0:
        logger.info("Omega samples not found for convergence diagnostics!")
    else:
        n_iterations, n_rows, n_columns = Omega_list[0].shape
        logger.info(f"Omega samples shape: (iterations: {n_iterations}, rows: {n_rows}, columns: {n_columns})")

        # For each element of the Omega matrix
        omega_convergence_metrics = []

        # Loop over each element of Omega
        for r in range(n_rows):
            for c in range(n_columns):  
                element_samples = []
                
                for chain in Omega_list:
                    if chain.shape[1] > r and chain.shape[2] > c:
                        # Extract samples for Omega[r,c] across iterations
                        samples = chain[:, r, c]
                        element_samples.append(samples)
                    else:
                        logger.info(f"Chain missing Omega[{r},{c}]. Skip for now.")
                        break
                
                if len(element_samples) == n_chains:
                    # Convert to 2D-array (n_chains, n_iterations)
                    element_samples_array = np.array(element_samples)
                    # Calculate R-hat value and Seff (effective sample size) for the individual Omega elements
                    rhat = calculate_rhat(element_samples_array[:,n_burnin:])
                    # Record the result
                    omega_convergence_metrics.append({'Row': r, 'Column': c, 'Rhat': rhat})
                else:
                    logger.info(f"Incomplete samples for Omega[{r},{c}]. Skip for now.")

        if omega_convergence_metrics:
            omega_df = pd.DataFrame(omega_convergence_metrics)
            omega_rhat_values = omega_df['Rhat'].values

            logger.info(f"\nOmega R-hat statistics:")
            logger.info(f"    Mean: {np.mean(omega_rhat_values):.3f}")
            logger.info(f"    Median: {np.median(omega_rhat_values):.3f}")
            logger.info(f"    Standard deviation: {np.std(omega_rhat_values):.3f}")
            logger.info(f"    Minimum: {np.min(omega_rhat_values):.3f}")
            logger.info(f"    Maximum: {np.max(omega_rhat_values):.3f}")  

            # Save convergence diagnostics for Omega
            convergence_path_omega = os.path.join(args.results_directory, 'convergence_diagnostics_Omega.txt')
            with open(convergence_path_omega, 'w') as file:
                file.write(f"Mean: {np.mean(omega_rhat_values):.3f}\n")
                file.write(f"Median: {np.median(omega_rhat_values):.3f}\n")
                file.write(f"Standard deviation: {np.std(omega_rhat_values):.3f}\n")
                file.write(f"Minimum: {np.min(omega_rhat_values):.3f}\n")
                file.write(f"Maximum: {np.max(omega_rhat_values):.3f}\n")

            logger.info(f"Convergence diagnostics for Omega saved to {convergence_path_omega}.")
        else:
            logger.info("No valid elements of Omega matrix found for convergence diagnostics.")
else:
    logger.info("No Omega samples found for convergence diagnostics.")


# 3. Compute convergence diagnostics for Gamma
if Gamma_list:
    n_chains = len(Gamma_list)
    if n_chains == 0:
        logger.info("Gamma samples not found for convergence diagnostics!")
    else:
        n_iterations, n_rows, n_columns = Gamma_list[0].shape
        logger.info(f"Gamma samples shape: (iterations: {n_iterations}, rows: {n_rows}, columns: {n_columns})")

        # For each element of the Gamma matrix
        gamma_convergence_metrics = []

        # Loop over each element of Gamma
        for r in range(n_rows):
            for c in range(n_columns):
                element_samples = []
                
                for chain in Gamma_list:
                    if chain.shape[1] > r and chain.shape[2] > c:
                        # Extract samples for Gamma[r,c] across iterations
                        samples = chain[:, r, c]
                        element_samples.append(samples)
                    else:
                        logger.info(f"Chain missing Gamma[{r},{c}]. Skip for now.")
                        break
                
                if len(element_samples) == n_chains:
                    # Convert to 2D-array (n_chains, n_iterations)
                    element_samples_array = np.array(element_samples)
                    # Calculate R-hat value and Seff (effective sample size) for the individual Gamma elements
                    rhat = calculate_rhat(element_samples_array[:,n_burnin:])
                    # Record the result
                    gamma_convergence_metrics.append({'Row': r, 'Column': c, 'Rhat': rhat})
                else:
                    logger.info(f"Incomplete samples for Gamma[{r},{c}]. Skip for now.")

        if gamma_convergence_metrics:
            gamma_df = pd.DataFrame(gamma_convergence_metrics)
            gamma_rhat_values = gamma_df['Rhat'].values

            logger.info(f"\nGamma R-hat statistics:")
            logger.info(f"    Mean: {np.mean(gamma_rhat_values):.3f}")
            logger.info(f"    Median: {np.median(gamma_rhat_values):.3f}")
            logger.info(f"    Standard deviation: {np.std(gamma_rhat_values):.3f}")
            logger.info(f"    Minimum: {np.min(gamma_rhat_values):.3f}")
            logger.info(f"    Maximum: {np.max(gamma_rhat_values):.3f}")  

            # Save convergence diagnostics for Gamma
            convergence_path_gamma = os.path.join(args.results_directory, 'convergence_diagnostics_Gamma.txt')
            with open(convergence_path_gamma, 'w') as file:
                file.write(f"Mean: {np.mean(gamma_rhat_values):.3f}\n")
                file.write(f"Median: {np.median(gamma_rhat_values):.3f}\n")
                file.write(f"Standard deviation: {np.std(gamma_rhat_values):.3f}\n")
                file.write(f"Minimum: {np.min(gamma_rhat_values):.3f}\n")
                file.write(f"Maximum: {np.max(gamma_rhat_values):.3f}\n")

            logger.info(f"Convergence diagnostics for Gamma saved to {convergence_path_gamma}.")
        else:
            logger.info("No valid elements of Gamma matrix found for convergence diagnostics.")
else:
    logger.info("No Gamma samples found for convergence diagnostics.")


# 4. Compute convergence diagnostics for Gamma_local_shrinkage
if Gamma_local_shrinkage_list:
    n_chains = len(Gamma_local_shrinkage_list)
    if n_chains == 0:
        logger.info("Gamma_local_shrinkage samples not found for convergence diagnostics!")
    else:
        n_iterations, n_rows, n_columns = Gamma_local_shrinkage_list[0].shape
        logger.info(f"Gamma_local_shrinkage samples shape: (iterations: {n_iterations}, rows: {n_rows}, columns: {n_columns})")

        # For each element of the Gamma_local_shrinkage matrix
        gamma_local_shrinkage_convergence_metrics = []

        # Loop over each element of Gamma_local_shrinkage
        for r in range(n_rows):
            for c in range(n_columns):
                element_samples = []
                
                for chain in Gamma_local_shrinkage_list:
                    if chain.shape[1] > r and chain.shape[2] > c:
                        # Extract samples for Gamma_local_shrinkage[r,c] across iterations
                        samples = chain[:, r, c]
                        element_samples.append(samples)
                    else:
                        logger.info(f"Chain missing Gamma_local_shrinkage[{r},{c}]. Skip for now.")
                        break
                
                if len(element_samples) == n_chains:
                    # Convert to 2D-array (n_chains, n_iterations)
                    element_samples_array = np.array(element_samples)
                    # Calculate R-hat value and Seff (effective sample size) for the individual Gamma_local_shrinkage elements
                    rhat = calculate_rhat(element_samples_array[:,n_burnin:])
                    # Record the result
                    gamma_local_shrinkage_convergence_metrics.append({'Row': r, 'Column': c, 'Rhat': rhat})
                else:
                    logger.info(f"Incomplete samples for Gamma_local_shrinkage[{r},{c}]. Skip for now.")

        if gamma_local_shrinkage_convergence_metrics:
            gamma_local_shrinkage_df = pd.DataFrame(gamma_local_shrinkage_convergence_metrics)
            gamma_local_shrinkage_rhat_values = gamma_local_shrinkage_df['Rhat'].values

            logger.info(f"\nGamma local shrinkage R-hat statistics:")
            logger.info(f"    Mean: {np.mean(gamma_local_shrinkage_rhat_values):.3f}")
            logger.info(f"    Median: {np.median(gamma_local_shrinkage_rhat_values):.3f}")
            logger.info(f"    Standard deviation: {np.std(gamma_local_shrinkage_rhat_values):.3f}")
            logger.info(f"    Minimum: {np.min(gamma_local_shrinkage_rhat_values):.3f}")
            logger.info(f"    Maximum: {np.max(gamma_local_shrinkage_rhat_values):.3f}")  

            # Save convergence diagnostics for Gamma local shrinkage
            convergence_path_gamma_local_shrinkage = os.path.join(args.results_directory, 'convergence_diagnostics_Gamma_local_shrinkage.txt')
            with open(convergence_path_gamma_local_shrinkage, 'w') as file:
                file.write(f"Mean: {np.mean(gamma_local_shrinkage_rhat_values):.3f}\n")
                file.write(f"Median: {np.median(gamma_local_shrinkage_rhat_values):.3f}\n")
                file.write(f"Standard deviation: {np.std(gamma_local_shrinkage_rhat_values):.3f}\n")
                file.write(f"Minimum: {np.min(gamma_local_shrinkage_rhat_values):.3f}\n")
                file.write(f"Maximum: {np.max(gamma_local_shrinkage_rhat_values):.3f}\n")

            logger.info(f"Convergence diagnostics for Gamma_local_shrinkage saved to {convergence_path_gamma_local_shrinkage}.")
        else:
            logger.info("No valid elements of Gamma_local_shrinkage matrix found for convergence diagnostics.")
else:
    logger.info("No Gamma_local_shrinkage samples found for convergence diagnostics.")


# 5. Compute convergence diagnostics for deltas
if deltas_list:
    n_chains = len(deltas_list)
    if n_chains == 0:
        logger.info("Delta samples not found for convergence diagnostics!")
    else:
        n_iterations, n_rank = deltas_list[0].shape
        logger.info(f"Delta samples shape: (iterations: {n_iterations}, rank: {n_rank})")

        # For each element of the deltas vector
        delta_convergence_metrics = []

        # Loop over each element of deltas
        for r in range(n_rank):
            element_samples = []
            
            for chain in deltas_list:
                if chain.shape[1] > r:
                    # Extract samples for deltas[r] across iterations
                    samples = chain[:, r]
                    element_samples.append(samples)
                else:
                    logger.info(f"Chain missing deltas[{r}]. Skip for now.")
                    break
            
            if len(element_samples) == n_chains:
                # Convert to 2D-array (n_chains, n_iterations)
                element_samples_array = np.array(element_samples)
                # Calculate R-hat value and Seff (effective sample size) for the individual delta elements
                rhat = calculate_rhat(element_samples_array[:,n_burnin:])
                # Record the result
                delta_convergence_metrics.append({'Rank': r, 'Rhat': rhat})
            else:
                logger.info(f"Incomplete samples for deltas[{r}]. Skip for now.")

        if delta_convergence_metrics:
            delta_df = pd.DataFrame(delta_convergence_metrics)
            delta_rhat_values = delta_df['Rhat'].values

            logger.info(f"\nDelta R-hat statistics:")
            logger.info(f"    Mean: {np.mean(delta_rhat_values):.3f}")
            logger.info(f"    Median: {np.median(delta_rhat_values):.3f}")
            logger.info(f"    Standard deviation: {np.std(delta_rhat_values):.3f}")
            logger.info(f"    Minimum: {np.min(delta_rhat_values):.3f}")
            logger.info(f"    Maximum: {np.max(delta_rhat_values):.3f}")  

            # Save convergence diagnostics for deltas
            convergence_path_deltas = os.path.join(args.results_directory, 'convergence_diagnostics_deltas.txt')
            with open(convergence_path_deltas, 'w') as file:
                file.write(f"Mean: {np.mean(delta_rhat_values):.3f}\n")
                file.write(f"Median: {np.median(delta_rhat_values):.3f}\n")
                file.write(f"Standard deviation: {np.std(delta_rhat_values):.3f}\n")
                file.write(f"Minimum: {np.min(delta_rhat_values):.3f}\n")
                file.write(f"Maximum: {np.max(delta_rhat_values):.3f}\n")
            
            logger.info(f"Convergence diagnostics for deltas saved to {convergence_path_deltas}.")
        else:
            logger.info("No valid elements of deltas found for convergence diagnostics.")
else:
    logger.info("No delta samples found for convergence diagnostics.")


# 6. Compute convergence diagnostics for variances
if variances_list:
    n_chains = len(variances_list)
    if n_chains == 0:
        logger.info("Variance samples not found for convergence diagnostics!")
    else:
        n_iterations, n_dimenions = variances_list[0].shape
        logger.info(f"Variance samples shape: (iterations: {n_iterations}, dimensions: {n_rank})")

        # For each element of the variances vector
        variance_convergence_metrics = []

        # Loop over each element of variances
        for d in range(n_dimenions):
            element_samples = []
            
            for chain in variances_list:
                if chain.shape[1] > d:
                    # Extract samples for variances[d] across iterations
                    samples = chain[:, d]
                    element_samples.append(samples)
                else:
                    logger.info(f"Chain missing variances[{d}]. Skip for now.")
                    break
            
            if len(element_samples) == n_chains:
                # Convert to 2D-array (n_chains, n_iterations)
                element_samples_array = np.array(element_samples)
                # Calculate R-hat value and Seff (effective sample size) for the individual variance elements
                rhat = calculate_rhat(element_samples_array[:,n_burnin:])
                # Record the result
                variance_convergence_metrics.append({'Dimension': d, 'Rhat': rhat})
            else:
                logger.info(f"Incomplete samples for variances[{d}]. Skip for now.")

        if variance_convergence_metrics:
            variance_df = pd.DataFrame(variance_convergence_metrics)   
            variance_rhat_values = variance_df['Rhat'].values

            logger.info(f"\nVariance R-hat statistics:")
            logger.info(f"    Mean: {np.mean(variance_rhat_values):.3f}")
            logger.info(f"    Median: {np.median(variance_rhat_values):.3f}")
            logger.info(f"    Standard deviation: {np.std(variance_rhat_values):.3f}")
            logger.info(f"    Minimum: {np.min(variance_rhat_values):.3f}")
            logger.info(f"    Maximum: {np.max(variance_rhat_values):.3f}")  

            # Save convergence diagnostics for variances
            convergence_path_variances = os.path.join(args.results_directory, 'convergence_diagnostics_variances.txt')
            with open(convergence_path_variances, 'w') as file:
                file.write(f"Mean: {np.mean(variance_rhat_values):.3f}\n")
                file.write(f"Median: {np.median(variance_rhat_values):.3f}\n")
                file.write(f"Standard deviation: {np.std(variance_rhat_values):.3f}\n")
                file.write(f"Minimum: {np.min(variance_rhat_values):.3f}\n")
                file.write(f"Maximum: {np.max(variance_rhat_values):.3f}\n")

            logger.info(f"Convergence diagnostics for variances saved to {convergence_path_variances}.")
        else:
            logger.info("No valid elements of variances found for convergence diagnostics.")
else:
    logger.info("No variance samples found for convergence diagnostics.")


# 7. Compute convergence diagnostics for MSE
if MSE_list:
    n_chains = len(MSE_list)
    if n_chains == 0:
        logger.info("MSE samples not found for convergence diagnostics!")
    else:
        n_iterations = MSE_list[0].shape[0]
        logger.info(f"MSE samples shape: (iterations: {n_iterations}")

        # For the MSE
        rhat_mse = calculate_rhat(np.array(MSE_list)[:,n_burnin:])
        logger.info(f"\nConvergence diagnostics for MSE:")
        logger.info(f"    R-hat: {rhat_mse:.3f}")

        # Save convergence diagnostics for MSE
        convergence_path_mse = os.path.join(args.results_directory, 'convergence_diagnostics_mse.txt')
        with open(convergence_path_mse, 'w') as file:
            file.write(f"R-hat: {rhat_mse:.3f}\n")

        logger.info(f"Convergence diagnostics for MSE saved to {convergence_path_mse}.")
else:
    logger.info("No MSE samples found for convergence diagnostics.")


# 8. Compute convergence diagnostics for PTVE
if PTVE_list:
    n_chains = len(PTVE_list)
    if n_chains == 0:
        logger.info("PTVE samples not found for convergence diagnostics!")
    else:
        n_iterations = PTVE_list[0].shape[0]
        logger.info(f"PTVE samples shape: (iterations: {n_iterations}")

        # For the PTVE
        rhat_ptve = calculate_rhat(np.array(PTVE_list)[:,n_burnin:])
        logger.info(f"\nConvergence diagnostics for PTVE:")
        logger.info(f"    R-hat: {rhat_ptve:.3f}")

        # Save convergence diagnostics for PTVE
        convergence_path_ptve = os.path.join(args.results_directory, 'convergence_diagnostics_ptve.txt')
        with open(convergence_path_ptve, 'w') as file:
            file.write(f"R-hat: {rhat_ptve:.3f}\n")
        
        logger.info(f"Convergence diagnostics for PTVE saved to {convergence_path_ptve}.")
else:
    logger.info("No PTVE samples found for convergence diagnostics.")

# Average MSE across the chains
if MSE_list:
    trimmed_mse_samples = [MSEs_chain[n_burnin:] if len(MSEs_chain) > n_burnin else MSEs_chain for MSEs_chain in MSE_list]
    average_mse_per_chain = [np.mean(MSE_chain) for MSE_chain in trimmed_mse_samples]
    overall_average_mse = np.mean(average_mse_per_chain)
    logger.info(f"Average MSE across all the chains after the burn-in: {overall_average_mse:.3f}")
else:
    overall_average_ptve = np.nan
    logger.info("No PTVE samples found to compute average PTVE.")

# Average PTVE across the chains
if PTVE_list:
    trimmed_ptve_samples = [PTVEs_chain[n_burnin:] if len(PTVEs_chain) > n_burnin else PTVEs_chain for PTVEs_chain in PTVE_list]
    average_ptve_per_chain = [np.mean(PTVE_chain) for PTVE_chain in trimmed_ptve_samples]
    overall_average_ptve = np.mean(average_ptve_per_chain)
    logger.info(f"Average PTVE across all the chains after the burn-in: {overall_average_ptve:.3f}")
else:
    overall_average_ptve = np.nan
    logger.info("No PTVE samples found to compute average PTVE.")



if 'psi_df' in locals() and 'omega_df' in locals() and 'gamma_df' in locals() and 'gamma_local_shrinkage_df' in locals() and 'delta_df' in locals() and 'variance_df' in locals():
    overall_mean_rhat = np.nanmean(np.concatenate(([psi_df['Rhat'], omega_df['Rhat'], gamma_df['Rhat'], gamma_local_shrinkage_df['Rhat'], delta_df['Rhat'], variance_df['Rhat']])))
    overall_median_rhat = np.nanmedian(np.concatenate(([psi_df['Rhat'], omega_df['Rhat'], gamma_df['Rhat'], gamma_local_shrinkage_df['Rhat'], delta_df['Rhat'], variance_df['Rhat']])))

logger.info(f"Overall mean R-hat value: {overall_mean_rhat:.3f}")
logger.info(f"Overall median R-hat value: {overall_median_rhat:.3f}")

if training_time_list:
    if None not in training_time_list:
        mean_training_time = np.array(training_time_list).mean()
    else:
        mean_training_time = np.nan

logger.info(f"Mean training time: {mean_training_time:.3f}")
