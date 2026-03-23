import numpy as np

def calculate_rhat(traces):
    n_chains = traces.shape[0]
    n_samples = traces.shape[1]
    chain_means = np.mean(traces, axis=1)
    overall_mean = np.mean(chain_means)

    # Calculate split R-hat value as described by Vehtari et al., 2021.

    # Between-chain variance
    B = n_samples * np.sum((chain_means - overall_mean) ** 2) / (n_chains - 1)

    # Within-chain variance
    W = np.sum(np.var(traces, axis=1, ddof=1)) / n_chains

    var_hat = (W * (n_samples - 1) / n_samples) + (B / n_samples)

    rhat = np.sqrt(var_hat / W)

    return rhat
