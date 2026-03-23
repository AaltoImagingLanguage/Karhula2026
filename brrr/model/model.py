import time
import numpy as np
import cupy as cp 

from cupyx.scipy.linalg import solve_triangular
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

class ln_BRRR:
    def __init__(self, seed):
        self.rng = cp.random.RandomState(seed=seed)


    def inverse(self, matrix):
        L = cp.linalg.cholesky(matrix)
        L_inv = solve_triangular(L, cp.identity(matrix.shape[0]), lower=True, check_finite=True)
        
        return L_inv.T @ L_inv
    

    def multivariate_normal(self, mean, covariance):
        return self.rng.multivariate_normal(mean=mean, cov=covariance, check_valid='raise', tol=1e-08, method='cholesky')

    
    # For simulating one-hot encoded covariates. Can be used, e.g., in a case where the responses originate
    # from different subjects and the covariates include the subject identifiers.
    def simulate_onehotencoded_covariates(self, n_observations, n_subjects, n_observations_per_subject=None):
        if n_observations_per_subject is None:
            n_observations_per_subject = n_observations // n_subjects
        
        covariates = cp.repeat(cp.eye(n_subjects), n_observations_per_subject, axis=0)
        
        return covariates

    
    def initialise_model_from_prior(self, n_observations, n_responses, n_covariates, rank, local_shrinkage_nu, 
                                    a1, a2, a_sigma, b_sigma, Omega_coefficient):
        precisions = self.rng.gamma(shape=a_sigma, scale=(1 / b_sigma), size=(n_responses,))
        variances = 1 / precisions

        deltas = cp.zeros(rank)
        deltas[0] = self.rng.gamma(shape=a1, scale=1)
        if rank > 1:
            deltas[1:] = self.rng.gamma(shape=a2, scale=1, size=(rank - 1,))

        taus = cp.cumprod(deltas)
        Psi = cp.zeros((n_covariates, rank))
        for i in range(n_covariates):
            Psi[i, :] = self.multivariate_normal(mean=cp.zeros(rank), covariance=cp.diag(1 / taus))

        Gamma_local_shrinkage = self.rng.gamma(shape=(local_shrinkage_nu / 2), scale=(2 / local_shrinkage_nu), size=(rank, n_responses))

        Gamma = cp.zeros((rank, n_responses))
        for j in range(n_responses):
            Gamma[:, j] = self.multivariate_normal(mean=cp.zeros(rank), covariance=cp.diag(1 / (taus * Gamma_local_shrinkage[:, j])))

        Omega = cp.zeros((n_observations, rank))
        for i in range(n_observations):
            Omega[i, :] = self.multivariate_normal(mean=cp.zeros(rank), covariance=cp.diag(Omega_coefficient / taus)) 
                                                                        
        result = {
            'n_observations': n_observations,
            'n_responses': n_responses,
            'n_covariates': n_covariates,
            'rank': rank,
            'local_shrinkage_nu': local_shrinkage_nu,
            'a1': a1,
            'a2': a2,
            'a_sigma': a_sigma,
            'b_sigma': b_sigma,
            'Omega_coefficient': Omega_coefficient,
            'Psi': Psi,
            'Omega': Omega,
            'Gamma': Gamma,
            'Gamma_local_shrinkage': Gamma_local_shrinkage,
            'deltas': deltas,
            'variances': variances
        }

        return result

    
    def initialise_model_with_LDA(self, n_observations, n_responses, n_covariates, n_subjects, rank, local_shrinkage_nu, 
                                  a1, a2, a_sigma, b_sigma, Omega_coefficient, responses, observations_per_subject):
        lda = LinearDiscriminantAnalysis(n_components=rank)
        lda.fit(cp.asnumpy(responses), np.repeat(np.arange(1, n_subjects + 1), observations_per_subject, axis=0))
        Gamma = cp.array(np.linalg.pinv(lda.scalings_[:,:rank], rtol=1e-12))
        
        precisions = self.rng.gamma(shape=a_sigma, scale=(1 / b_sigma), size=(n_responses,))
        variances = 1 / precisions

        deltas = cp.zeros(rank)
        deltas[0] = self.rng.gamma(shape=a1, scale=1)
        if rank > 1:
            deltas[1:] = self.rng.gamma(shape=a2, scale=1, size=(rank - 1))

        taus = cp.cumprod(deltas)
        Psi = cp.zeros((n_covariates, rank))
        for i in range(n_covariates):
            Psi[i, :] = self.multivariate_normal(mean=cp.zeros(rank), covariance=cp.diag(1 / taus))

        Gamma_local_shrinkage = self.rng.gamma(shape=(local_shrinkage_nu / 2), scale=(2 / local_shrinkage_nu), size=(rank, n_responses))

        Omega = cp.zeros((n_observations, rank))
        for i in range(n_observations):
            Omega[i, :] = self.multivariate_normal(mean=cp.zeros(rank), covariance=cp.diag(Omega_coefficient / taus)) 

        result = {
            'n_observations': n_observations,
            'n_responses': n_responses,
            'n_covariates': n_covariates,
            'rank': rank,
            'local_shrinkage_nu': local_shrinkage_nu,
            'a1': a1,
            'a2': a2,
            'a_sigma': a_sigma,
            'b_sigma': b_sigma,
            'Omega_coefficient': Omega_coefficient,
            'Psi': Psi,
            'Omega': Omega,
            'Gamma': Gamma,
            'Gamma_local_shrinkage': Gamma_local_shrinkage,
            'deltas': deltas,
            'variances': variances
        }

        return result

    
    def simulate_data(self, n_observations, n_subjects, n_responses, n_covariates, rank, local_shrinkage_nu, 
                      a1, a2, a_sigma, b_sigma, Omega_coefficient, n_observations_per_subject=None):        
        model = self.initialise_model_from_prior(n_observations=n_observations, n_responses=n_responses, n_covariates=n_covariates, 
                                                 rank=rank, local_shrinkage_nu=local_shrinkage_nu, a1=a1, a2=a2, 
                                                 a_sigma=a_sigma, b_sigma=b_sigma, Omega_coefficient=Omega_coefficient)

        covariates = self.simulate_onehotencoded_covariates(n_observations=n_observations, n_subjects=n_subjects, n_observations_per_subject=n_observations_per_subject)

        Noise = cp.zeros((n_observations, n_responses))
        for i in range(n_observations):
            Noise[i, :] = self.multivariate_normal(mean=cp.zeros(n_responses), covariance=cp.diag(model['variances']))

        responses = covariates @ model['Psi'] @ model['Gamma'] + model['Omega'] @ model['Gamma'] + Noise

        result = {**model, **{ 'responses': responses, 'covariates': covariates, 'Noise': Noise }}

        return result
    
    
    def PTVE(self, responses, covariates, Psi, Gamma):
        variation_through_covariates = cp.var(covariates @ Psi @ Gamma, axis=0).sum()
        variation_in_responses = cp.var(responses, axis=0).sum()
        
        return variation_through_covariates / variation_in_responses

    
    def MSE(self, responses, covariates, Psi, Gamma, Omega):
        predictions = (covariates @ Psi + Omega) @ Gamma

        return cp.mean((responses-predictions)**2)

    
    def update_Psi(self, responses, covariates, rank, Omega_coefficient, Gamma, deltas, variances):
        n_covariates = covariates.shape[1]
        taus = cp.cumprod(deltas)
        cov_Y = cp.diag(variances)
        cov_Omega = cp.diag(Omega_coefficient / taus)
        cov_Y_Omega = Gamma.T @ cov_Omega @ Gamma + cov_Y
        cov_Y_Omega_inv = self.inverse(cov_Y_Omega)
        cov_Psi_prior_inv = cp.kron(cp.diag(taus), cp.identity(n_covariates))

        C = Gamma @ cov_Y_Omega_inv @ Gamma.T
        C = (C + C.T) / 2

        R = covariates.T @ covariates
        
        cov_Psi = self.inverse(cov_Psi_prior_inv + cp.kron(C, R))        
        mean_Psi = cov_Psi @ (covariates.T @ responses @ cov_Y_Omega_inv @ Gamma.T).T.flatten()
        Psi_vec = self.multivariate_normal(mean=mean_Psi, covariance=cov_Psi)  

        Psi = Psi_vec.reshape((rank, n_covariates)).T

        return Psi
    

    def update_Gamma(self, responses, covariates, Psi, Omega, Gamma_local_shrinkage, deltas, variances):
        X_star = covariates @ Psi + Omega
        taus = cp.cumprod(deltas)
        precisions = Gamma_local_shrinkage * taus.reshape((-1, 1))

        Gamma = cp.zeros_like(Gamma_local_shrinkage)

        for j in range(Gamma.shape[1]):
            cov_posterior = self.inverse(cp.diag(precisions[:,j]) + (1 / variances[j]) * X_star.T @ X_star)
            mean_posterior = ((1 / variances[j]) * cov_posterior @ X_star.T @ responses[:,j]).flatten()
            Gamma[:, j] = self.multivariate_normal(mean=mean_posterior, covariance=cov_posterior)

        return Gamma

    
    def update_Omega(self, responses, covariates, rank, Omega_coefficient, Psi, Gamma, variances, deltas):
        n_observations = responses.shape[0]
        Y_star = responses - covariates @ Psi @ Gamma
        Omega = cp.zeros((n_observations, rank))
        cov_Y_star_inv = cp.diag(1 / variances)
        cov_Omega_prior_diag = Omega_coefficient / cp.cumprod(deltas)

        cov_Omega_posterior = self.inverse( cp.diag(1 / cov_Omega_prior_diag) + Gamma @ cov_Y_star_inv @ Gamma.T )

        for i in range(n_observations):    
            mean_Omega_posterior = (cov_Omega_posterior @ Gamma @ cov_Y_star_inv @ Y_star[i,:].reshape((-1, 1))).flatten()
            Omega[i,:] = self.multivariate_normal(mean=mean_Omega_posterior, covariance=cov_Omega_posterior)

        return Omega


    def update_deltas(self, n_observations, n_responses, n_covariates, a1, a2, rank, Omega_coefficient, Psi, Omega, Gamma, Gamma_local_shrinkage, deltas):
        a_delta = a1 + ((n_covariates + n_observations + n_responses) * rank) / 2
        b_delta = 1
        deltas_posterior = deltas

        for h in range(rank):
            tmp_1 = cp.sum(Psi[:, h] ** 2)
            tmp_2 = cp.sum(Omega[:, h] ** 2) / Omega_coefficient
            tmp_3 = cp.sum(Gamma_local_shrinkage[h, :] * Gamma[h, :] ** 2)

            if h == 0:
                b_delta += 0.5 * (tmp_1 + tmp_2 + tmp_3)
                continue
            tmp_tau = cp.prod(cp.delete(deltas_posterior, 0)[0:h])

            b_delta += 0.5 * tmp_tau * (tmp_1 + tmp_2 + tmp_3)

        delta_proposal = self.rng.gamma(shape=a_delta, scale=(1 / b_delta))
        deltas_posterior[0] = delta_proposal

        for m in range(1, rank):
            a_delta = a2 + ((n_covariates + n_observations + n_responses) * (rank - m + 1)) / 2
            b_delta = 1
            for h in range(m, rank):
                tmp_1 = cp.sum(Psi[:, h] ** 2)
                tmp_2 = cp.sum(Omega[:, h] ** 2) / Omega_coefficient
                tmp_3 = cp.sum(Gamma_local_shrinkage[h, :] * Gamma[h, :] ** 2)

                tmp_tau = cp.prod(cp.delete(deltas_posterior, m)[0:h])

                b_delta += 0.5 * tmp_tau * (tmp_1 + tmp_2 + tmp_3)

            delta_proposal = self.rng.gamma(shape=a_delta, scale=(1 / b_delta))
            deltas_posterior[m] = delta_proposal

        return deltas_posterior


    def update_Gamma_local_shrinkage(self, local_shrinkage_nu, Gamma, deltas):
        a = (local_shrinkage_nu + 1) / 2
        taus = cp.cumprod(deltas)
        Gamma_local_shrinkage = cp.zeros_like(Gamma)

        for j in range(Gamma_local_shrinkage.shape[1]):
            b = 0.5 * (local_shrinkage_nu + taus * Gamma[:,j]**2)
            Gamma_local_shrinkage[:, j] = self.rng.gamma(shape=a, scale=(1 / b))

        return Gamma_local_shrinkage

    
    def update_variances(self, responses, covariates, a_sigma, b_sigma, Psi, Omega, Gamma):
        n_observations = responses.shape[0]
        Y_star = responses - covariates @ Psi @ Gamma - Omega @ Gamma
        
        a = a_sigma + n_observations / 2
        b = b_sigma + 0.5 * cp.sum(Y_star**2, axis=0)
        
        precisions = self.rng.gamma(shape=a, scale=(1 / b))
        
        return 1 / precisions

    
    def gibbs_sampler(self, responses, covariates, model, n_iterations, rank, local_shrinkage_nu, a1, a2, a_sigma, b_sigma, 
                      Omega_coefficient, start_time=None, logger=None):
        n_observations                  = responses.shape[0]
        n_responses                     = responses.shape[1]
        n_covariates                    = covariates.shape[1]
        
        Psis                            = cp.zeros((n_iterations + 1, n_covariates, rank))
        Omegas                          = cp.zeros((n_iterations + 1, responses.shape[0], rank))
        Gammas                          = cp.zeros((n_iterations + 1, rank, n_responses))
        Gamma_local_shrinkages          = cp.zeros((n_iterations + 1, rank, n_responses))
        deltas                          = cp.zeros((n_iterations + 1, rank))
        variances                       = cp.zeros((n_iterations + 1, n_responses))
        PTVEs                           = cp.zeros(n_iterations + 1)
        MSEs                            = cp.zeros(n_iterations + 1)

        Psis[0,:,:]                     = model['Psi']
        Omegas[0,:,:]                   = model['Omega']
        Gammas[0,:,:]                   = model['Gamma']
        Gamma_local_shrinkages[0,:,:]   = model['Gamma_local_shrinkage']
        deltas[0,:]                     = model['deltas']
        variances[0,:]                  = model['variances']

        PTVEs[0]                        = self.PTVE(responses=responses, covariates=covariates, Psi=model['Psi'], Gamma=model['Gamma'])
        MSEs[0]                         = self.MSE(responses=responses, covariates=covariates, Psi=model['Psi'], Gamma=model['Gamma'], Omega=model['Omega'])
        

        for i in range(1, n_iterations + 1):
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, {time.time() - start_time} s from start")
            
            Psis[i,:,:] = self.update_Psi(responses=responses, covariates=covariates, rank=rank, Omega_coefficient=Omega_coefficient, Gamma=Gammas[i - 1], deltas=deltas[i - 1], variances=variances[i - 1])
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, updated Psi {time.time() - start_time} s from start")
            
            Omegas[i,:,:] = self.update_Omega(responses=responses, covariates=covariates, rank=rank, Omega_coefficient=Omega_coefficient, Psi=Psis[i], Gamma=Gammas[i-1], variances=variances[i - 1], deltas=deltas[i - 1])
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, updated Omega {time.time() - start_time} s from start")
            
            Gammas[i,:,:] = self.update_Gamma(responses=responses, covariates=covariates, Psi=Psis[i], Omega=Omegas[i], Gamma_local_shrinkage=Gamma_local_shrinkages[i-1], deltas=deltas[i-1], variances=variances[i-1])
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, updated Gamma {time.time() - start_time} s from start")
            
            deltas[i,:] = self.update_deltas(n_observations=n_observations, n_responses=n_responses, n_covariates=n_covariates, a1=a1, a2=a2, rank=rank, Omega_coefficient=Omega_coefficient, Psi=Psis[i], Omega=Omegas[i], Gamma=Gammas[i], Gamma_local_shrinkage=Gamma_local_shrinkages[i - 1], deltas=deltas[i - 1])
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, updated deltas {time.time() - start_time} s from start")
            
            Gamma_local_shrinkages[i,:,:] = self.update_Gamma_local_shrinkage(local_shrinkage_nu=local_shrinkage_nu, Gamma=Gammas[i], deltas=deltas[i])
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, updated local shrinkage for Gamma {time.time() - start_time} s from start")
            
            variances[i,:] = self.update_variances(responses=responses, covariates=covariates, a_sigma=a_sigma, b_sigma=b_sigma, Psi=Psis[i], Omega=Omegas[i], Gamma=Gammas[i])
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, updated variances {time.time() - start_time} s from start")
            
            PTVEs[i] = self.PTVE(responses=responses, covariates=covariates, Psi=Psis[i], Gamma=Gammas[i])
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, reported PTVE of {PTVEs[i]}, {time.time() - start_time} s from start")
            
            MSEs[i] = self.MSE(responses=responses, covariates=covariates, Psi=Psis[i], Gamma=Gammas[i], Omega=Omegas[i])
            if logger is not None and start_time is not None:
                logger.info(f"Gibbs sampling, iteration: {i}, reported MSE of {MSEs[i]}, {time.time() - start_time} s from start")

        if logger is not None:
            logger.info(f"Gibbs sampling finished.")

        result = {'Psis': cp.asnumpy(Psis),
                  'Omegas': cp.asnumpy(Omegas),
                  'Gammas': cp.asnumpy(Gammas),
                  'Gamma_local_shrinkages': cp.asnumpy(Gamma_local_shrinkages),
                  'deltas': cp.asnumpy(deltas),
                  'variances': cp.asnumpy(variances),
                  'PTVEs': cp.asnumpy(PTVEs),
                  'MSEs': cp.asnumpy(MSEs)}

        return result
