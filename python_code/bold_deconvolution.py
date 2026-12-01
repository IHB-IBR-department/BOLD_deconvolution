from typing import Tuple

import numpy as np
from scipy.stats import gamma

def ridge_regress_deconvolution(BOLD: np.ndarray,
                                TR: float,
                                alpha: float = 0.005,
                                NT: int = 16,
                                xb: np.ndarray = None,
                                Hxb: np.ndarray = None) -> np.ndarray:
    """
    Deconvolves a preprocessed BOLD signal into neuronal time series
    based on selected temporal basis set (by default: discrete cosine
    set convolved with canonical HRF) and ridge regression.

    This function does not use confound regressors (e.g., motion).
    This function does not perform whitening and temporal filtering.
    The BOLD input signal must already be pre-processed.

    :param BOLD: Preprocessed BOLD signal (numpy array)
    :type BOLD: numpy.ndarray (NxROI)
    :param TR: Time repetition, in seconds
    :type TR: float
    :param alpha: Regularization parameter, defaults to 0.005
    :type alpha: float, optional
    :param NT: Microtime resolution (number of time bins per scan), defaults to 16
    :type NT: int, optional
    :param xb: Temporal basis set in microtime resolution
    :type xb: numpy.ndarray (N*NT x K)
    :param Hxb: Convolved temporal basis set in scan resolution
    :type Hxb: numpy.ndarray (N x K)
    :return: Deconvolved neuronal time series
    :rtype: numpy.ndarray

    :raises ValueError: If the BOLD signal is empty
    :raises ZeroDivisionError: If the time repetition (TR) is zero
    """

    if len(BOLD) == 0:
        raise ValueError('BOLD signal is empty.')
    if TR == 0:
        raise ZeroDivisionError('TR should be more than 0')
    N = len(BOLD)  # Scan duration, [dynamics]

    if xb is None and Hxb is not None:
        raise ValueError("Both xb and Hxb should be specified, or neither of them")
    if Hxb is None and xb is not None:
        raise ValueError("Both xb and Hxb should be specified, or neither of them")

    if xb is None:
        xb, Hxb = compute_xb_Hxb(N, NT, TR) # Use discrete cosine set convolved with canonical HRF

    # Perform ridge regression
    C = np.linalg.solve(Hxb.T @ Hxb + alpha * np.eye(Hxb.shape[1]), Hxb.T @ BOLD)

    # Recover neuronal signal
    neuro = xb @ C

    return neuro.ravel() if neuro.ndim == 2 and neuro.shape[1] == 1 else neuro


def compute_xb_Hxb(N: int, NT: int, TR: float) -> Tuple[np.ndarray, np.ndarray]:
    dt = TR / NT
    k = np.arange(0, N * NT, NT)  # Microtime to scan time indices

    # Create canonical HRF in microtime resolution (identical to SPM12 cHRF)
    t = np.arange(int(np.floor(32 / dt)) + 1) * dt
    hrf = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6
    hrf = hrf / np.sum(hrf)

    # Create convolved discrete cosine set
    M = N * NT + 128
    xb = dctmtx_numpy_vect(M, N)
    Hxb = np.zeros((N, N))
    for i in range(N):
        Hx = np.convolve(xb[:, i], hrf, mode='full')
        Hxb[:, i] = Hx[k + 128]
    xb = xb[128:, :]
    return xb, Hxb


def dctmtx_numpy_vect(N: int, K: int) -> np.ndarray:
    n = np.arange(N)
    C = np.zeros((N, K))
    C[:, 0] = 1 / np.sqrt(N)
    k = np.arange(1, K)
    C[:, 1:K] = np.sqrt(2 / N) * np.cos(np.pi * (2 * n[:, np.newaxis] + 1) * k / (2 * N))
    return C


