# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Frozen copy of origin/main 1a93fa254's torch ``infer_nonsta_dir``.

Verbatim from ``causalts/cdnots/phase3_utils.py`` (``infer_nonsta_dir``) and
``causalts/ci_tests/kci.py`` (``rbf_kernel_gpu``, ``apply_H``) at that
commit, before the array backend; ``tla`` is ``causalts.utils.torch_linalg``,
unchanged since. ``tests/test_infer_nonsta_dir_backends.py`` asserts that the
ported ``infer_nonsta_dir(..., backend="torch")`` returns exactly (``==``) what
this copy returns, in the same process. Do not edit the functions below.
"""

import torch

from causalts.utils import torch_linalg as tla

# fmt: off
# flake8: noqa


def rbf_kernel_gpu(x, width="empirical"):
    """
    Compute the RBF kernel for a single variable.

    Args:
        x (torch.Tensor): Input tensor.
        width (str or float, optional): Kernel bandwidth ('empirical', 'median', or a float). Defaults to "empirical".

    Returns:
        torch.Tensor: RBF kernel matrix.
    """
    T = x.size(0)
    if len(x.shape) == 1:
        x = x.reshape(-1, 1)

    if width == "empirical":
        if T < 200:
            width = 1.2
        elif T < 1200:
            width = 0.7
        else:
            width = 0.4
    elif width == "median":
        if T > 500:
            dist = torch.nn.functional.pdist(x[:500], p=2)
        else:
            dist = torch.nn.functional.pdist(x, p=2)
        positive_dists = dist[dist > 0]
        if len(positive_dists) == 0:
            width = 1.0
        else:
            width = (
                torch.sqrt(torch.tensor(x.size(1), dtype=torch.float32))
                * positive_dists.median()
            )

    w = 1.0 / (width**2)
    return torch.exp(-w * torch.cdist(x, x, p=2) ** 2)


def apply_H(K):
    """
    Center a kernel matrix using the centering matrix H = I - 1/n.

    Args:
        K (torch.Tensor): Kernel matrix.

    Returns:
        torch.Tensor: Centered kernel matrix.
    """
    T = K.shape[0]
    K_colsums = K.sum(axis=0)
    K_allsum = K_colsums.sum()
    return K - (K_colsums[None, :] + K_colsums[:, None]) / T + (K_allsum / T**2)


def main_infer_nonsta_dir(X, Y, c_indx, width="empirical"):
    """Estimate the test statistic to decide the orientation (equation 16 in cd-nod paper).

    Parameters
    ----------
    X : array-like
        1D or 2D array or DataFrame.
    Y : array-like
        1D or 2D array or DataFrame.
    c_indx : array-like
        Time index.
    width : str
        Kernel width.

    Returns
    -------
    float
        Test statistic.
    """

    T, d = X.shape

    tensor_X = torch.tensor(X.values).to(torch.float)
    tensor_Y = torch.tensor(Y.values).to(torch.float)
    c_indx = c_indx.tail(X.shape[0])
    tensor_C = torch.tensor(c_indx.values).to(torch.float)

    if torch.cuda.is_available():
        tensor_X = tensor_X.cuda()
        tensor_Y = tensor_Y.cuda()
        tensor_C = tensor_C.cuda()

    # normalize
    if X.ndim != 1:
        tensor_X = tensor_X - torch.mean(tensor_X, 0)
        std_x = torch.std(tensor_X, 0)
        tensor_X = tensor_X @ torch.diag(1 / std_x)
    else:
        tensor_X = tensor_X - torch.mean(tensor_X, 0)
        std_x = torch.std(tensor_X, 0)
        tensor_X = tensor_X / std_x
        tensor_X = tensor_X.reshape(-1, 1)

    if Y.ndim != 1:
        tensor_Y = tensor_Y - torch.mean(tensor_Y, 0)
        std_y = torch.std(tensor_Y, 0)
        tensor_Y = tensor_Y @ torch.diag(1 / std_y)
    else:
        tensor_Y = tensor_Y - torch.mean(tensor_Y, 0)
        std_y = torch.std(tensor_Y, 0)
        tensor_Y = tensor_Y / std_y
        tensor_Y = tensor_Y.reshape(-1, 1)

    lambd = 2  # may need training
    Ml = []
    kyy = rbf_kernel_gpu(tensor_Y, width)

    # P(Y|X)
    kxx = rbf_kernel_gpu(tensor_X, width)
    ktt = rbf_kernel_gpu(tensor_C, 1).float()

    invK = tla.pinv_hermitian(
        kxx * ktt + lambd * torch.eye(T, device=tensor_X.device)
    )  # symmetric matrix
    kxx3 = kxx**3
    prod_invK = invK @ kyy @ invK
    Ml = (1 / T**2) * ktt * (kxx3 * prod_invK) * ktt  # linear kernel
    D = (
        (torch.diag(torch.diag(Ml)) @ torch.ones(Ml.shape, device=tensor_X.device))
        + (torch.ones(Ml.shape, device=tensor_X.device) @ torch.diag(torch.diag(Ml)))
        - 2 * Ml
    )  # square distance
    dists = torch.tril(D, -1).reshape(-1)
    sigma2_square = torch.median(dists[dists > 0])  # Gaussian kernel
    Mg = torch.exp(-D / sigma2_square / 2)

    # P(X)
    invK2 = tla.pinv_hermitian(ktt + lambd * torch.eye(T, device=tensor_X.device))
    Ml2 = ktt @ invK2 @ kxx @ invK2 @ ktt  # linear kernel
    D2 = (
        (torch.diag(torch.diag(Ml2)) @ torch.ones(Ml2.shape, device=tensor_X.device))
        + (torch.ones(Ml2.shape, device=tensor_X.device) @ torch.diag(torch.diag(Ml2)))
        - 2 * Ml2
    )
    dists = torch.tril(D2, -1).reshape(-1)
    sigma2_square2 = torch.median(dists[dists > 0])
    Mg2 = torch.exp(-D2 / sigma2_square2 / 2)

    Mg = apply_H(Mg)
    Mg2 = apply_H(Mg2)
    summ = (Mg.T * Mg2).sum().cpu().item()
    testStat = (1 / T**2) * summ

    return testStat
# fmt: on
