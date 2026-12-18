import numpy as np

def kl_divergence_normal(mu_p, sigma_p, mu_q, sigma_q):
    first = (mu_q - mu_p)**2 / (sigma_q)**2
    sec = (sigma_p)**2 / (sigma_q)**2
    thr = np.log(sec)
    KL = 0.5 * ( first + sec - thr - 1)
    return float(KL)
    return 0.0
