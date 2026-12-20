"""
This file has been modified by Mohammad Fesanghary on July 28 2025.
Original Author: Jakob Runge <jakob@jakob-runge.com>
Original Package: tigramite
Original License: GNU General Public License v3.0
"""

# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import print_function

import copy
import itertools
import math
import warnings
from collections import defaultdict

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from scipy.special import logsumexp


def _generate_noise(covar_matrix, time=1000, use_inverse=False):
    """
    Generate a multivariate normal distribution using correlated innovations.

    Parameters
    ----------
    covar_matrix : array
        Covariance matrix of the random variables
    time : int
        Sample size
    use_inverse : bool, optional
        Negate the off-diagonal elements and invert the covariance matrix
        before use

    Returns
    -------
    noise : array
        Random noise generated according to covar_matrix
    """
    # Pull out the number of nodes from the shape of the covar_matrix
    n_nodes = covar_matrix.shape[0]
    # Make a deep copy for use in the inverse case
    this_covar = covar_matrix
    # Take the negative inverse if needed
    if use_inverse:
        this_covar = copy.deepcopy(covar_matrix)
        this_covar *= -1
        this_covar[np.diag_indices_from(this_covar)] *= -1
        this_covar = np.linalg.inv(this_covar)
    # Return the noise distribution
    return np.random.multivariate_normal(
        mean=np.zeros(n_nodes), cov=this_covar, size=time
    )


def _check_stability(graph):
    """
    Raises an AssertionError if the input graph corresponds to a non-stationary
    process.

    Parameters
    ----------
    graph : array
        Lagged connectivity matrices. Shape is (n_nodes, n_nodes, max_delay+1)
    """
    # Get the shape from the input graph
    n_nodes, _, period = graph.shape
    # Set the top section as the horizontally stacked matrix of
    # shape (n_nodes, n_nodes * period)
    stability_matrix = scipy.sparse.hstack(
        [scipy.sparse.lil_matrix(graph[:, :, t_slice]) for t_slice in range(period)]
    )
    # Extend an identity matrix of shape
    # (n_nodes * (period - 1), n_nodes * (period - 1)) to shape
    # (n_nodes * (period - 1), n_nodes * period) and stack the top section on
    # top to make the stability matrix of shape
    # (n_nodes * period, n_nodes * period)
    stability_matrix = scipy.sparse.vstack(
        [stability_matrix, scipy.sparse.eye(n_nodes * (period - 1), n_nodes * period)]
    )
    # Check the number of dimensions to see if we can afford to use a dense
    # matrix
    n_eigs = stability_matrix.shape[0]
    if n_eigs <= 25:
        # If it is relatively low in dimensionality, use a dense array
        stability_matrix = stability_matrix.todense()
        eigen_values, _ = scipy.linalg.eig(stability_matrix)
    else:
        # If it is a large dimensionality, convert to a compressed row sorted
        # matrix, as it may be easier for the linear algebra package
        stability_matrix = stability_matrix.tocsr()
        # Get the eigen values of the stability matrix
        eigen_values = scipy.sparse.linalg.eigs(
            stability_matrix, k=(n_eigs - 2), return_eigenvectors=False
        )
    # Ensure they all have less than one magnitude
    assert np.all(np.abs(eigen_values) < 1.0), (
        "Values given by time lagged connectivity matrix corresponds to a "
        + " non-stationary process!"
    )


def _check_initial_values(initial_values, shape):
    """
    Raises an AssertionError if the input initial values:
        * Are not a numpy array OR
        * Do not have the shape (n_nodes, max_delay+1)

    Parameters
    ----------
    initial_values : numpy.ndarray
        Initial values for each node.
    shape : tuple
        Required shape, (n_nodes, max_delay+1).
    """
    # Ensure it is a numpy array
    assert isinstance(
        initial_values, np.ndarray
    ), "User must provide initial_values as a numpy.ndarray"
    # Check the shape is correct
    assert initial_values.shape == shape, (
        "Initial values must be of shape (n_nodes, max_delay+1)"
        + "\n current shape : "
        + str(initial_values.shape)
        + "\n desired shape : "
        + str(shape)
    )


def _var_network(
    graph, add_noise=True, inno_cov=None, invert_inno=False, T=100, initial_values=None
):
    """
    Returns a vector-autoregressive process with correlated innovations.

    Useful for testing.

    Example:
        graph=numpy.array([[[0.2,0.,0.],[0.5,0.,0.]],
                           [[0.,0.1,0. ],[0.3,0.,0.]]])

        represents a process

        X_1(t) = 0.2 X_1(t-1) + 0.5 X_2(t-1) + eps_1(t)
        X_2(t) = 0.3 X_2(t-1) + 0.1 X_1(t-2) + eps_2(t)

        with inv_inno_cov being the negative (except for diagonal) inverse
        covariance matrix of (eps_1(t), eps_2(t)) OR inno_cov being
        the covariance. Initial values can also be provided.


    Parameters
    ----------
    graph : array
        Lagged connectivity matrices. Shape is (n_nodes, n_nodes, max_delay+1)
    add_noise : bool, optional (default: True)
        Flag to add random noise or not
    inno_cov : array, optional (default: None)
        Covariance matrix of innovations.
    invert_inno : bool, optional (default : False)
        Flag to negate off-diagonal elements of inno_cov and invert it before
        using it as the covariance matrix of innovations
    T : int, optional (default: 100)
        Sample size.

    initial_values : array, optional (default: None)
        Initial values for each node. Shape is (n_nodes, max_delay+1), i.e. must
        be of shape (graph.shape[1], graph.shape[2]).

    Returns
    -------
    X : array
        Array of realization.
    """

    n_nodes, _, period = graph.shape

    time = T
    # Test stability
    _check_stability(graph)

    # Generate the returned data
    data = np.random.randn(n_nodes, time)
    # Load the initial values
    if initial_values is not None:
        # Check the shape of the initial values
        _check_initial_values(initial_values, data[:, :period].shape)
        # Input the initial values
        data[:, :period] = initial_values

    # Check if we are adding noise
    noise = None
    if add_noise:
        # Use inno_cov if it was provided
        if inno_cov is not None:
            noise = _generate_noise(inno_cov, time=time, use_inverse=invert_inno)
        # Otherwise just use uncorrelated random noise
        else:
            noise = np.random.randn(time, n_nodes)

    for a_time in range(period, time):
        data_past = np.repeat(
            data[:, a_time - period : a_time][:, ::-1].reshape(1, n_nodes, period),
            n_nodes,
            axis=0,
        )
        data[:, a_time] = (data_past * graph).sum(axis=2).sum(axis=1)
        if add_noise:
            data[:, a_time] += noise[a_time]

    return data.transpose()


def _iter_coeffs(parents_neighbors_coeffs):
    """
    Iterator through the current parents_neighbors_coeffs structure.  Mainly to
    save repeated code and make it easier to change this structure.

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Yields
    -------
    (node_id, parent_id, time_lag, coeff) : tuple
        Tuple defining the relationship between nodes across time
    """
    # Iterate through all defined nodes
    for node_id in list(parents_neighbors_coeffs):
        # Iterate over parent nodes and unpack node and coeff
        for (parent_id, time_lag), coeff in parents_neighbors_coeffs[node_id]:
            # Yield the entry
            yield node_id, parent_id, time_lag, coeff


def _check_parent_neighbor(parents_neighbors_coeffs):
    """
    Checks to insure input parent-neighbor connectivity input is sane.  This
    means that:
        * all time lags are non-positive
        * all parent nodes are included as nodes themselves
        * all node indexing is contiguous
        * all node indexing starts from zero
    Raises a ValueError if any one of these conditions are not met.

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.
    """
    # Initialize some lists for checking later
    all_nodes = set()
    all_parents = set()
    # Iterate through variables
    for j in list(parents_neighbors_coeffs):
        # Cache all node ids to ensure they are contiguous
        all_nodes.add(j)
    # Iterate through all nodes
    for j, i, tau, _ in _iter_coeffs(parents_neighbors_coeffs):
        # Check all time lags are equal to or less than zero
        if tau > 0:
            raise ValueError(
                "Lag between parent {} and node {}".format(i, j)
                + " is {} > 0, must be <= 0!".format(tau)
            )
        # Cache all parent ids to ensure they are mentioned as node ids
        all_parents.add(i)
    # Check that all nodes are contiguous from zero
    all_nodes_list = sorted(list(all_nodes))
    if all_nodes_list != list(range(len(all_nodes_list))):
        raise ValueError(
            "Node IDs in input dictionary must be contiguous"
            + " and start from zero!\n"
            + " Found IDs : ["
            + ",".join(map(str, all_nodes_list))
            + "]"
        )
    # Check that all parent nodes are mentioned as a node ID
    if not all_parents.issubset(all_nodes):
        missing_nodes = sorted(list(all_parents - all_nodes))
        all_parents_list = sorted(list(all_parents))
        raise ValueError(
            "Parent IDs in input dictionary must also be in set"
            + " of node IDs."
            + "\n Parent IDs "
            + " ".join(map(str, all_parents_list))
            + "\n Node IDs "
            + " ".join(map(str, all_nodes_list))
            + "\n Missing IDs "
            + " ".join(map(str, missing_nodes))
        )


def _check_symmetric_relations(a_matrix):
    """
    Check if the argument matrix is symmetric.  Raise a value error with details
    about the offending elements if it is not.  This is useful for checking the
    instantaneously linked nodes have the same link strength.

    Parameters
    ----------
    a_matrix : 2D numpy array
        Relationships between nodes at tau = 0. Indexed such that first index is
        node and second is parent, i.e. node j with parent i has strength
        a_matrix[j,i]
    """
    # Check it is symmetric
    if not np.allclose(a_matrix, a_matrix.T, rtol=1e-10, atol=1e-10):
        # Store the disagreement elements
        bad_elems = ~np.isclose(a_matrix, a_matrix.T, rtol=1e-10, atol=1e-10)
        bad_idxs = np.argwhere(bad_elems)
        error_message = ""
        for node, parent in bad_idxs:
            # Check that we haven't already printed about this pair
            if bad_elems[node, parent]:
                error_message += (
                    "Parent {:d} of node {:d}".format(parent, node)
                    + " has coefficient {:f}.\n".format(a_matrix[node, parent])
                    + "Parent {:d} of node {:d}".format(node, parent)
                    + " has coefficient {:f}.\n".format(a_matrix[parent, node])
                )
            # Check if we already printed about this one
            bad_elems[node, parent] = False
            bad_elems[parent, node] = False
        raise ValueError(
            "Relationships between nodes at tau=0 are not"
            + " symmetric!\n"
            + error_message
        )


def _find_max_time_lag_and_node_id(parents_neighbors_coeffs):
    """
    Function to find the maximum time lag in the parent-neighbors-coefficients
    object, as well as the largest node ID

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Returns
    -------
    (max_time_lag, max_node_id) : tuple
        Tuple of the maximum time lag and maximum node ID
    """
    # Default maximum lag and node ID
    max_time_lag = 0
    max_node_id = len(parents_neighbors_coeffs.keys()) - 1
    # Iterate through the keys in parents_neighbors_coeffs
    for j, _, tau, _ in _iter_coeffs(parents_neighbors_coeffs):
        # Find max lag time
        max_time_lag = max(max_time_lag, abs(tau))
        # Find the max node ID
        # max_node_id = max(max_node_id, j)
    # Return these values
    return max_time_lag, max_node_id


####
def _get_true_parent_neighbor_dict(parents_neighbors_coeffs):
    """
    Function to return the dictionary of true parent neighbor causal
    connections in time.

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Returns
    -------
    true_parent_neighbor : dict
        Dictionary of lists of tuples.  The dictionary is keyed by node ID, the
        list stores the tuple values (parent_node_id, time_lag)
    """
    # Initialize the returned dictionary of lists
    true_parents_neighbors = defaultdict(list)
    for j in parents_neighbors_coeffs:
        for link_props in parents_neighbors_coeffs[j]:
            i, tau = link_props[0]
            coeff = link_props[1]
            # Add parent node id and lag if non-zero coeff
            if coeff != 0.0:
                true_parents_neighbors[j].append((i, tau))
    # Return the true relations
    return true_parents_neighbors


def _get_covariance_matrix(parents_neighbors_coeffs):
    """
    Determines the covariance matrix for correlated innovations

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Returns
    -------
    covar_matrix : numpy array
        Covariance matrix implied by the parents_neighbors_coeffs.  Used to
        generate correlated innovations.
    """
    # Get the total number of nodes
    _, max_node_id = _find_max_time_lag_and_node_id(parents_neighbors_coeffs)
    n_nodes = max_node_id + 1
    # Initialize the covariance matrix
    covar_matrix = np.identity(n_nodes)
    # Iterate through all the node connections
    for j, i, tau, coeff in _iter_coeffs(parents_neighbors_coeffs):
        # Add to covar_matrix if node connection is instantaneous
        if tau == 0:
            covar_matrix[j, i] = coeff
    return covar_matrix


def _get_lag_connect_matrix(parents_neighbors_coeffs):
    """
    Generates the lagged connectivity matrix from a parent-neighbor
    connectivity dictionary.  Used to generate the input for _var_network

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format:
        {..., j:[((var1, lag1), coef1), ((var2, lag2), coef2), ...], ...} for
        all variables where vars must be in [0..N-1] and lags <= 0 with number
        of variables N.

    Returns
    -------
    connect_matrix : numpy array
        Lagged connectivity matrix. Shape is (n_nodes, n_nodes, max_delay+1)
    """
    # Get the total number of nodes and time lag
    max_time_lag, max_node_id = _find_max_time_lag_and_node_id(parents_neighbors_coeffs)
    n_nodes = max_node_id + 1
    n_times = max_time_lag + 1
    # Initialize full time graph
    connect_matrix = np.zeros((n_nodes, n_nodes, n_times))
    for j, i, tau, coeff in _iter_coeffs(parents_neighbors_coeffs):
        # If there is a non-zero time lag, add the connection to the matrix
        if tau != 0:
            connect_matrix[j, i, -(tau + 1)] = coeff
    # Return the connectivity matrix
    return connect_matrix


def var_process(
    parents_neighbors_coeffs,
    T=1000,
    use="inv_inno_cov",
    verbosity=0,
    initial_values=None,
):
    """Returns a vector-autoregressive process with correlated innovations.

    Wrapper around var_network with possibly more user-friendly input options.

    Parameters
    ----------
    parents_neighbors_coeffs : dict
        Dictionary of format: {..., j:[((var1, lag1), coef1), ((var2, lag2),
        coef2), ...], ...} for all variables where vars must be in [0..N-1]
        and lags <= 0 with number of variables N. If lag=0, a nonzero value
        in the covariance matrix (or its inverse) is implied. These should be
        the same for (i, j) and (j, i).
    use : str, optional (default: 'inv_inno_cov')
        Specifier, either 'inno_cov' or 'inv_inno_cov'.
        Any other specifier will result in non-correlated noise.
        For debugging, 'no_noise' can also be specified, in which case random
        noise will be disabled.
    T : int, optional (default: 1000)
        Sample size.
    verbosity : int, optional (default: 0)
        Level of verbosity.
    initial_values : array, optional (default: None)
        Initial values for each node. Shape must be (N, max_delay+1)

    Returns
    -------
    data : array-like
        Data generated from this process
    true_parent_neighbor : dict
        Dictionary of lists of tuples.  The dictionary is keyed by node ID, the
        list stores the tuple values (parent_node_id, time_lag)

    Raises
    ------
    AssertionError
        If the lagged coefficients give a non-stationary process. The check is
        an ``assert`` statement, so ``python -O`` skips it.
    """
    # Check the input parents_neighbors_coeffs dictionary for sanity
    _check_parent_neighbor(parents_neighbors_coeffs)
    # Generate the true parent neighbors graph
    true_parents_neighbors = _get_true_parent_neighbor_dict(parents_neighbors_coeffs)
    # Generate the correlated innovations
    innos = _get_covariance_matrix(parents_neighbors_coeffs)
    # Generate the lagged connectivity matrix for _var_network
    connect_matrix = _get_lag_connect_matrix(parents_neighbors_coeffs)
    # Default values as per 'inno_cov'
    add_noise = True
    invert_inno = False
    # Use the correlated innovations
    if use == "inno_cov":
        if verbosity > 0:
            print("\nInnovation Cov =\n%s" % str(innos))
    # Use the inverted correlated innovations
    elif use == "inv_inno_cov":
        invert_inno = True
        if verbosity > 0:
            print("\nInverse Innovation Cov =\n%s" % str(innos))
    # Do not use any noise
    elif use == "no_noise":
        add_noise = False
        if verbosity > 0:
            print("\nNo noise added; Innovation Cov (unused) =\n%s" % str(innos))
    # Use decorrelated noise
    else:
        innos = None
    # Ensure the innovation matrix is symmetric if it is used
    if (innos is not None) and add_noise:
        _check_symmetric_relations(innos)
    # Generate the data using _var_network
    data = _var_network(
        graph=connect_matrix,
        add_noise=add_noise,
        inno_cov=innos,
        invert_inno=invert_inno,
        T=T,
        initial_values=initial_values,
    )
    # Return the data
    return data, true_parents_neighbors


class _Graph:
    r"""Helper class to handle graph properties.

    Parameters
    ----------
    vertices : list
        List of nodes.
    """

    def __init__(self, vertices):
        self.graph = defaultdict(list)
        self.V = vertices

    def addEdge(self, u, v):
        """Adding edge to graph."""
        self.graph[u].append(v)

    def isCyclicUtil(self, v, visited, recStack):
        """Utility function to return whether graph is cyclic."""
        # Mark current node as visited and
        # adds to recursion stack
        visited[v] = True
        recStack[v] = True

        # Recur for all neighbours
        # if any neighbour is visited and in
        # recStack then graph is cyclic
        for neighbour in self.graph[v]:
            if not visited[neighbour]:
                if self.isCyclicUtil(neighbour, visited, recStack):
                    return True
            elif recStack[neighbour]:
                return True

        # The node needs to be popped from
        # recursion stack before function ends
        recStack[v] = False
        return False

    def isCyclic(self):
        """Returns whether graph is cyclic."""
        visited = [False] * self.V
        recStack = [False] * self.V
        for node in range(self.V):
            if not visited[node]:
                if self.isCyclicUtil(node, visited, recStack):
                    return True
        return False

    def topologicalSortUtil(self, v, visited, stack):
        """A recursive function used by topologicalSort ."""
        # Mark the current node as visited.
        visited[v] = True

        # Recur for all the vertices adjacent to this vertex
        for i in self.graph[v]:
            if not visited[i]:
                self.topologicalSortUtil(i, visited, stack)

        # Push current vertex to stack which stores result
        stack.insert(0, v)

    def topologicalSort(self):
        """A sorting function."""
        # Mark all the vertices as not visited
        visited = [False] * self.V
        stack = []

        # Call the recursive helper function to store Topological
        # Sort starting from all vertices one by one
        for i in range(self.V):
            if not visited[i]:
                self.topologicalSortUtil(i, visited, stack)

        return stack


def structural_causal_process(
    links,
    T,
    noises=None,
    func_map=None,
    intervention=None,
    intervention_type="hard",
    transient_fraction=0.2,
    seed=None,
):
    """Returns a time series generated from a structural causal process.

    Allows lagged and contemporaneous dependencies and includes the option
    to have intervened variables or particular samples.

    The interventional data is in particular useful for generating ground
    truth for the CausalEffects class.

    In more detail, the method implements a generalized additive noise model process of the form

    .. math:: X^j_t = \\eta^j_t + \\sum_{X^i_{t-\\tau}\\in \\mathcal{P}(X^j_t)}
              c^i_{\\tau} f^i_{\\tau}(X^i_{t-\\tau})

    Links have the format ``{0:[((i, -tau), coeff, func),...], 1:[...],
    ...}`` where ``func`` is a key into ``func_map``, whose value is the
    (possibly nonlinear) Python callable of one argument, and ``coeff`` is the
    multiplication factor. The noise distributions of :math:`\\eta^j` can be
    specified in ``noises``.

    Through the parameters ``intervention`` and ``intervention_type`` the model
    can also be generated with intervened variables.

    Parameters
    ----------
    links : dict
        Dictionary of format: {0:[((i, -tau), coeff, func),...], 1:[...],
        ...} with one key per variable ``0..N-1``, where ``i`` must be in
        [0..N-1] and ``-tau`` is a non-positive Python ``int`` (``tau >= 0``).
        ``coeff`` must be a float (a Python or NumPy float; an ``int`` such as
        ``1`` is rejected) and ``func`` a key of ``func_map``, not the
        callable itself.
    T : int
        Sample size.
    noises : list of callables or array, optional
        One callable per variable, called as ``noises[j](n)`` with
        ``n = T + floor(transient_fraction * T)`` and returning ``n`` draws.
        If an array, it must have shape ``(T + floor(transient_fraction * T),
        N)``. Default: standard normal draws from a
        ``np.random.RandomState(seed)``.
    func_map : dict
        Required (``None`` raises ``ValueError``). Maps each ``func`` key used
        in ``links`` to a callable of one argument, e.g.
        ``{"linear": lambda x: x}``.
    intervention : dict, optional
        Dictionary of format: {1:np.array, ...} containing only keys of intervened
        variables with the value being the array of length T with interventional values.
        Set values to np.nan to leave specific time points of a variable un-intervened.
        The first ``max_lag`` rows of the full series (transient included) are
        initial conditions, left as pure noise, so an intervention value that
        falls on them is not applied (with a ``UserWarning``); this concerns
        the first ``max_lag - floor(transient_fraction * T)`` returned rows,
        if any.
    intervention_type : str or dict
        Dictionary of format: {1:'hard',  3:'soft', ...} to specify whether intervention is
        hard (set value) or soft (add value) for variable j. If str, all interventions have
        the same type.
    transient_fraction : float
        Added fraction of T used as a transient. In total a realization of length
        ``T + floor(transient_fraction * T)`` is generated, and the first
        ``floor(transient_fraction * T)`` rows are cut off.
    seed : int, optional (default: None)
        Random seed.

    Returns
    -------
    data : numpy.ndarray
        Data generated from this process, ``float32``, shape (T, N).
    nonvalid : bool
        True if data has NaNs or infinities.

    """
    random_state = np.random.RandomState(seed)

    if func_map is None:
        raise ValueError("function map is needed")

    N = len(links.keys())
    if noises is None:
        noises = [random_state.randn for j in range(N)]

    if N != max(links.keys()) + 1:
        raise ValueError("links keys must match N.")

    if isinstance(noises, np.ndarray):
        if noises.shape != (T + int(math.floor(transient_fraction * T)), N):
            raise ValueError("noises.shape must match ((transient_fraction + 1)*T, N).")
    else:
        if N != len(noises):
            raise ValueError("noises keys must match N.")

    # Check parameters
    max_lag = 0
    contemp_dag = _Graph(N)
    for j in range(N):
        for link_props in links[j]:
            var, lag = link_props[0]
            coeff = link_props[1]
            func = link_props[2]
            # if lag == 0:
            #     contemp = True
            if var not in range(N):
                raise ValueError("var must be in 0..{}.".format(N - 1))
            if "float" not in str(type(coeff)):
                raise ValueError("coeff must be float.")
            if not isinstance(lag, int) or lag > 0:
                raise ValueError("lag must be non-positive int.")
            max_lag = max(max_lag, abs(lag))

            # Create contemp DAG
            if var != j and lag == 0:
                contemp_dag.addEdge(var, j)

    if contemp_dag.isCyclic() == 1:
        raise ValueError("Contemporaneous links must not contain cycle.")

    causal_order = contemp_dag.topologicalSort()

    if intervention is not None:
        if intervention_type is None:
            intervention_type = {j: "hard" for j in intervention}
        elif isinstance(intervention_type, str):
            intervention_type = {j: intervention_type for j in intervention}
        for j in intervention.keys():
            if len(intervention[j]) != T:
                raise ValueError(
                    "intervention array for j=%s must be of length T = %d" % (j, T)
                )
            if j not in intervention_type.keys():
                raise ValueError(
                    "intervention_type dictionary must contain entry for %s" % (j)
                )

    transient = int(math.floor(transient_fraction * T))

    if intervention is not None and max_lag > transient:
        # Rows before max_lag are initial conditions and never visited by the
        # loop below, so intervention values there are not applied.
        n_skip = min(max_lag - transient, T)
        skipped = sorted(
            j
            for j in intervention
            if not np.all(np.isnan(np.asarray(intervention[j][:n_skip], dtype=float)))
        )
        if skipped:
            warnings.warn(
                f"Intervention values in the first {n_skip} returned row(s) are "
                f"not applied (variables {skipped}): rows before max_lag="
                f"{max_lag} of the full series are initial conditions, and the "
                f"transient ({transient} rows) does not cover them. Raise "
                "transient_fraction, or set those entries to np.nan.",
                UserWarning,
                stacklevel=2,
            )

    data = np.zeros((T + transient, N), dtype="float32")
    for j in range(N):
        if isinstance(noises, np.ndarray):
            data[:, j] = noises[:, j]
        else:
            data[:, j] = noises[j](T + transient)

    for t in range(max_lag, T + transient):
        for j in causal_order:
            if (
                intervention is not None
                and j in intervention
                and t >= transient
                and not np.isnan(intervention[j][t - transient])
            ):
                if intervention_type[j] == "hard":
                    data[t, j] = intervention[j][t - transient]
                    # Move to next j and skip link_props-loop from parents below
                    continue
                else:
                    data[t, j] += intervention[j][t - transient]

            # This loop is only entered if intervention_type != 'hard'
            for link_props in links[j]:
                var, lag = link_props[0]
                coeff = link_props[1]
                func = func_map[link_props[2]]
                data[t, j] += coeff * func(data[t + lag, var])

    data = data[transient:]

    nonvalid = np.any(np.isnan(data)) or np.any(np.isinf(data))

    return data, nonvalid


# ---------------------------------------------------------------------------
# Noise / mechanism regimes for robustness evaluation.
#
# Each regime draws mean-zero noise with unit variance by default, so a
# comparison across regimes isolates the *shape* of the noise rather than its
# scale. The two exceptions are deliberate: ``heteroscedastic`` and
# ``history_dependent`` modulate their own variance, which is the property
# being tested. ``simulate_scp_with_noise`` uses this package's link format,
# ``{j: [((i, -lag), coeff, func_name_or_callable), ...]}``.
# ---------------------------------------------------------------------------

NOISE_REGIMES = (
    "gaussian",  # control
    "laplace",  # non-Gaussian, heavy tails (FANTOM regime)
    "student_t",  # non-Gaussian, very heavy tails (df=3)
    "uniform",  # non-Gaussian, light/bounded tails
    "exponential",  # non-Gaussian, skewed
    "heteroscedastic",  # noise scale grows with the conditional mean (FANTOM)
    "history_dependent",  # ARCH(1)-like: noise variance depends on the past (Rhino)
    "pnl",  # Post-Nonlinear: x = g(f(pa)+noise), g monotone (FANTOM/PNL)
)
_REGIME_IDX = {r: i for i, r in enumerate(NOISE_REGIMES)}


def _draw_noise(regime, det, prev, rng):
    """One mean-0 noise sample for a given regime (unit-variance base except the
    state/history-dependent regimes, whose variance is intentionally modulated)."""
    if regime == "gaussian":
        return rng.standard_normal()
    if regime == "laplace":
        return rng.laplace(0.0, 1.0 / np.sqrt(2.0))  # var 1
    if regime == "student_t":
        df = 3.0
        return rng.standard_t(df) * np.sqrt((df - 2.0) / df)  # var 1, heavy tails
    if regime == "uniform":
        return rng.uniform(-np.sqrt(3.0), np.sqrt(3.0))  # var 1
    if regime == "exponential":
        return rng.exponential(1.0) - 1.0  # var 1, skewed
    if regime == "heteroscedastic":
        # FANTOM's location-scale SEM (Rahmani & Frossard, arXiv:2506.17065):
        # x = f(pa) + g(pa)*eps, g>0. Here g(pa) = 0.3 + 0.7*|f(pa)|.
        scale = 0.3 + 0.7 * min(abs(det), 5.0)
        return rng.standard_normal() * scale
    if regime == "history_dependent":
        sigma = np.sqrt(0.3 + 0.5 * min(prev * prev, 25.0))  # ARCH(1), b<1 stationary
        return rng.standard_normal() * sigma
    if regime == "pnl":
        return rng.standard_normal()  # g applied outside
    raise ValueError(f"unknown noise regime: {regime!r}")


def _g_pnl(u):
    """Post-nonlinear distortion for the PNL model x=g(f(pa)+n) (Zhang & Hyvarinen,
    UAI 2009). g'(u)=1+1.2*sech^2(1.5u) in (1,2.2] -> strictly monotone, invertible,
    and visibly nonlinear across the range."""
    return u + 0.8 * np.tanh(1.5 * u)


def contemporaneous_order(links, N):
    """Topological order over the lag-0 subgraph, or raise if it is cyclic.

    Contemporaneous parents have to be evaluated before their children within a
    single timestep. Returning an order (rather than skipping lag-0 links, as
    this module used to) is what makes ``contemp_fraction`` mean anything: a
    skipped link stays in the ground truth while contributing nothing to the
    data, so every method is scored against an edge that cannot be found.
    """
    parents = {j: set() for j in range(N)}
    for j in range(N):
        for it, coeff, _f in links.get(j, []):
            i, lagneg = it
            if int(lagneg) == 0 and int(i) != j and float(coeff) != 0.0:
                parents[j].add(int(i))

    order, seen = [], set()
    while len(order) < N:
        ready = [j for j in range(N) if j not in seen and parents[j] <= seen]
        if not ready:
            raise ValueError(
                "contemporaneous links contain a cycle; a lag-0 subgraph must "
                "be a DAG to be simulable"
            )
        for j in sorted(ready):
            order.append(j)
            seen.add(j)
    return order


def simulate_scp_with_noise(
    links, N, max_lag, T, regime, rng, func_map, noise_sd=1.0, burn_in=300
):
    """Step-wise SCP simulation with a configurable noise regime, reproducing
    ``x_j(t) = sum_pa coeff*func(x_pa(t-lag)) + noise`` (or PNL: g(...+noise)).

    Uses this package's link format ``{j: [((i, -lag), coeff, func), ...]}`` where
    ``func`` is a name into ``func_map`` or a callable.

    Contemporaneous (lag-0) parents ARE evaluated, in topological order within
    each timestep. Skipping them puts lag-0 edges in the ground truth and not in
    the sample -- an edge no method can find, scored against every method. A
    cyclic lag-0 subgraph raises.

    ``max_lag`` must be at least the largest link lag: the first
    ``max(max_lag, 1)`` rows are initial conditions, and a longer link lag
    reads rows before the start, which wrap around to the end of the buffer
    (still zeros) instead of the intended past values. Such links warn.
    """
    resolved = {}
    for j in range(N):
        rp = []
        for it, coeff, f in links.get(j, []):
            i, lagneg = it
            lag = -int(lagneg)
            fn = f if callable(f) else func_map[str(f)]
            rp.append((int(i), lag, float(coeff), fn))
        resolved[j] = rp

    longest = max((lag for rp in resolved.values() for _, lag, _, _ in rp), default=0)
    if longest > max(max_lag, 1):
        warnings.warn(
            f"a link has lag {longest} > max_lag={max_lag}: the first rows of the "
            "simulation read values before the start of the series (wrapped "
            "around to the end of the buffer) instead of their true past. "
            f"Pass max_lag={longest} or more.",
            UserWarning,
            stacklevel=2,
        )

    order = contemporaneous_order(links, N)

    Tb = T + burn_in
    X = np.zeros((Tb, N))
    X[: max(max_lag, 1)] = rng.standard_normal((max(max_lag, 1), N))
    for t in range(max(max_lag, 1), Tb):
        for j in order:
            det = 0.0
            for i, lag, coeff, fn in resolved[j]:
                det += coeff * fn(X[t - lag, i])
            n = _draw_noise(regime, det, X[t - 1, j], rng)
            u = det + noise_sd * n
            X[t, j] = _g_pnl(u) if regime == "pnl" else u
    return X[burn_in:]


def _validate_offsets(log_offset, N):
    """One finite log-scale offset per variable, or raise."""
    supplied = {int(j): float(v) for j, v in dict(log_offset).items()}
    if set(supplied) != set(range(N)) or not all(
        np.isfinite(v) for v in supplied.values()
    ):
        raise ValueError(
            "log_offset must hold one finite value for each of the "
            f"{N} variables; got {len(supplied)} entries"
        )
    return supplied


def simulate_scp_with_scale_edges(
    links,
    scale_links,
    N,
    max_lag,
    T,
    regime,
    rng,
    func_map,
    noise_sd=1.0,
    burn_in=300,
    interaction_links=None,
    calibration_T=6000,
    calibration_iters=24,
    calibration_tol=1e-4,
    calibration_check_tol=0.15,
    return_offsets=False,
    log_offset=None,
):
    """Simulate an SCP in which some parents act on the noise *scale* only.

    Same recursion as :func:`simulate_scp_with_noise`, with one addition: each
    effect ``j`` may have a set of *scale parents* in ``scale_links``, which
    enter the conditional variance and not the conditional mean::

        x_j(t) = f(mean parents) + sigma_j(t) * eps,
        log sigma_j(t) = o_j + sum_s coeff_s * tanh(x_s(t - lag_s))

    where ``o_j`` is not analytic: it is solved for numerically so that
    ``E[sigma_j^2] = 1`` (see the calibration block below).

    This exists because the plain ``heteroscedastic`` regime sets
    ``g = 0.3 + 0.7*|f(pa)|`` -- the scale is a deterministic function of the
    mean, so every edge carrying variance signal also carries mean signal and a
    mean-based test loses nothing. A scale parent has **no** mean effect, so the
    edge is visible only to a test sensitive to conditional variance. Such edges
    belong in the ground truth: they are real causal edges.

    **Additive in the log scale, on purpose.** The first version of this used
    ``g = 0.3 + 0.7*min(|sum_s coeff_s * x_s|, 5)``, and every pathology it
    produced traces to that one line:

    * the aggregate was CLIPPED, so once ``|sum|`` left ``[-5, 5]`` the scale
      was pinned at 3.8 and every scale edge into that target was exactly dead
      -- present in the ground truth, absent from the conditional distribution.
      Measured on an accepted seed: ``std(g) = 0`` with 100% cap occupancy.
    * scale parents entered ONE absolute value, so they could cancel each other
      and adding a parent could weaken or silence the ones already there. Edge
      sets nested under ``scale_frac``; realised signal did not.
    * ``|.|`` is even, so a parent's effect on the scale reversed sign at 0.

    Each parent now contributes its own bounded additive term, so no parent can
    silence another, nothing saturates, and raising ``scale_frac`` genuinely
    adds signal rather than rearranging it. ``tanh`` keeps ``log sigma``
    bounded by ``sum_s |coeff_s|``, which bounds ``sigma`` itself -- necessary
    because an unbounded log scale is an explosive multiplicative recursion.
    The per-target offset ``o_j`` holds ``E[sigma^2]`` at 1 so a target's
    variance does not grow with its number of scale parents; without it,
    scale-parent COUNT would itself be a signal.

    A target with no scale parents is HOMOSCEDASTIC here, rather than falling
    back to the mean-coupled regime. The fallback meant that raising
    ``scale_frac`` switched each newly touched target's noise model instead of
    only adding an edge to it, so the sweep confounded "more variance-only
    edges" with "a different noise process".

    ``scale_links`` uses the same shape as ``links``,
    ``{j: [((i, -lag), coeff, ignored), ...]}``; the function slot is unused
    because scale parents enter linearly in magnitude.

    ``interaction_links`` optionally adds cross-parent product terms,
    ``{j: [(((a, -la), (b, -lb)), coeff), ...]}``, contributing
    ``coeff * tanh(x_a(t-la)) * tanh(x_b(t-lb))`` to the mean; the factors are
    squashed because a raw product diverges. A record may carry a third
    element, a callable ``g(u, v)``, which replaces the product (the
    interaction add-on of :func:`generate_scp`). Every other mechanism family
    here is additive in the parents -- ``f`` is applied to one parent at a time
    and summed -- so no amount of choosing ``f`` produces effect modification,
    where the influence of one driver depends on the level of another. The
    interacting parents are already parents, so the ground-truth edge set does
    not change: this varies the functional form, not the graph.
    """
    resolved = {}
    for j in range(N):
        rp = []
        for it, coeff, f in links.get(j, []):
            i, lagneg = it
            fn = f if callable(f) else func_map[str(f)]
            rp.append((int(i), -int(lagneg), float(coeff), fn))
        resolved[j] = rp

    resolved_inter = {}
    for j in range(N):
        rp = []
        for rec in (interaction_links or {}).get(j, []):
            (ita, itb), coeff = rec[0], rec[1]
            g = rec[2] if len(rec) > 2 else None
            if g is not None and not callable(g):
                raise TypeError(f"interaction term form must be callable, got {g!r}")
            rp.append(
                (
                    int(ita[0]),
                    -int(ita[1]),
                    int(itb[0]),
                    -int(itb[1]),
                    float(coeff),
                    g,
                )
            )
        resolved_inter[j] = rp

    resolved_scale = {}
    for j in range(N):
        rp = []
        for it, coeff, _f in scale_links.get(j, []):
            i, lagneg = it
            rp.append((int(i), -int(lagneg), float(coeff)))
        resolved_scale[j] = rp

    # No energy/filler machinery, and no variance/autocorrelation/count
    # matching: all of it serves to hide a VARYING scale in-degree, which
    # _draw_scale_edges removes by construction. It also does not work. The
    # number of scale parents is otherwise readable off one univariate
    # statistic -- log sigma is a sum of k terms, so the residual is a scale
    # mixture whose excess kurtosis grows with k (d=8, T=1000, 60 seeds, 480
    # targets: -0.02 / 1.88 / 4.81 / 8.11 for k = 0 / 1 / 2 / 3, AUC 0.999 from
    # kurtosis alone, surviving OLS residuals and standardisation). Matching
    # each moment in turn still leaves AUC 0.78 from E[|r/sd(r)|], a latent
    # tanh(AR(1)) driver not sharing the law of a transformed real parent.
    any_scale = any(resolved_scale[j] for j in range(N))

    def _simulate(sim_rng, log_offset, n_steps=None):
        steps = Tb if n_steps is None else n_steps
        X = np.zeros((steps, N))
        X[: max(max_lag, 1)] = sim_rng.standard_normal((max(max_lag, 1), N))
        for t in range(max(max_lag, 1), steps):
            for j in order:
                det = 0.0
                for i, lag, coeff, fn in resolved[j]:
                    det += coeff * fn(X[t - lag, i])
                for a, la, b, lb, coeff, g in resolved_inter[j]:
                    if g is not None:
                        # A bounded form from the interaction add-on.
                        det += coeff * float(g(X[t - la, a], X[t - lb, b]))
                        continue
                    # Squash each factor before multiplying. A raw product of
                    # two unbounded parents grows quadratically and diverges --
                    # the blow-up is multiplicative, so coefficient damping
                    # cannot rescue it. tanh bounds the term by |coeff| while
                    # keeping the cross derivative non-zero, which is the whole
                    # point: the effect of one parent depends on the other's
                    # level.
                    det += coeff * np.tanh(X[t - la, a]) * np.tanh(X[t - lb, b])
                if resolved_scale[j]:
                    # Additive in the log scale, one bounded term per parent,
                    # so parents cannot cancel and nothing saturates.
                    log_sigma = log_offset[j]
                    for i, lag, coeff in resolved_scale[j]:
                        log_sigma += coeff * np.tanh(X[t - lag, i])
                    n = np.exp(log_sigma) * sim_rng.standard_normal()
                else:
                    n = _draw_noise(regime, det, X[t - 1, j], sim_rng)
                u = det + noise_sd * n
                X[t, j] = _g_pnl(u) if regime == "pnl" else u
        return X

    order = contemporaneous_order(links, N)
    Tb = T + burn_in
    zero = {j: 0.0 for j in range(N)}
    if not any_scale:
        # Validated here too, so an invalid log_offset on an interaction-only
        # call is rejected rather than ignored.
        if log_offset is not None:
            _validate_offsets(log_offset, N)
        out = _simulate(rng, zero)[burn_in:]
        return (out, dict(zero)) if return_offsets else out

    def _log_m2(C, log_offset, n_steps):
        """log E[sigma_j^2] per target, read off the KNOWN log scale.

        Not from squared realised shocks: sigma is a deterministic function of
        the trajectory, so squaring the observed innovation only adds the
        eps^2 Monte Carlo noise back into a quantity we can evaluate exactly.
        Reduced with logsumexp because exp(2 * log_sigma) overflows well
        before log_sigma does.
        """
        out = {}
        for j in range(N):
            if not resolved_scale[j]:
                out[j] = 0.0
                continue
            # Drop the whole burn-in, not just max_lag. The transient is where
            # the scale recursion is furthest from stationarity, and at the
            # defaults it was ~300 of 2300 calibration points.
            ls = np.full(n_steps - burn_in, log_offset[j])
            for i, lag, coeff in resolved_scale[j]:
                ls = ls + coeff * np.tanh(C[burn_in - lag : n_steps - lag, i])
            out[j] = float(logsumexp(2.0 * ls) - np.log(ls.size))
        return out

    # Calibration solves a FIXED POINT, not a one-shot correction. The offsets
    # that hold E[sigma_j^2] at 1 satisfy
    #
    #     o_j = -0.5 * log E_{pi(o)}[exp(2 S_j)],
    #
    # where the expectation is over the stationary law UNDER THOSE OFFSETS. The
    # previous version evaluated it under the zero-offset law and took a single
    # step. In a recursive SCP that is not a small error: changing a target's
    # noise scale changes its trajectory, which changes the scale parents of
    # every downstream and feedback-connected target. Measured on the one-pass
    # version (d=8, max_lag=3, T=5000, oracle residuals), mean innovation second
    # moment by scale in-degree 1/2/3/5 was 0.958 / 0.806 / 0.628 / 0.149
    # against a target of 1. Since the innovation scale IS the signal-to-noise
    # ratio, a sweep over scale_frac was mostly a sweep over SNR.
    #
    # Iterating the same update to convergence fixes it because each pass
    # re-measures under the current offsets.
    Tc = calibration_T + burn_in
    # Dedicated streams, spawned rather than read out of the bit generator's
    # state dict -- the old `rng.bit_generator.state["state"]["state"]` layout
    # is PCG64-specific and raises KeyError under Philox or MT19937.
    pilot_rng, check_rng = rng.spawn(2)
    pilot_state = pilot_rng.bit_generator.state

    # Supplied offsets skip calibration entirely. Without this the offsets
    # stored on a bundle are archival only: replaying a bundle re-runs the
    # numerical search, so any change to calibration_T or to the search itself
    # silently returns different data under the same seed (measured at
    # calibration_T 6000 -> 1000: max trajectory difference 0.502, max offset
    # difference 0.0636). With it, a stored bundle is exactly replayable.
    if log_offset is not None:
        supplied = _validate_offsets(log_offset, N)
        out = _simulate(rng, supplied)[burn_in:]
        return (out, supplied) if return_offsets else out

    log_offset = dict(zero)
    for _ in range(calibration_iters):
        # Same pilot stream every pass, so successive iterates differ only by
        # the offsets and the sequence cannot wander on shock noise.
        pilot_rng.bit_generator.state = pilot_state
        C = _simulate(pilot_rng, log_offset, n_steps=Tc)
        # BREAK rather than continue: a non-finite pilot otherwise reaches
        # production with whatever offsets it holds, returning an uncalibrated
        # sample (coefficients of 1000 give inf trajectories and offsets of
        # exactly 0.0). The raise is deferred to the independent check below so
        # there is a single rejection path.
        if not np.all(np.isfinite(C)):
            break
        lm2 = _log_m2(C, log_offset, Tc)
        step = {j: -0.5 * lm2[j] for j in range(N)}
        if not all(np.isfinite(s) for s in step.values()):
            break
        log_offset = {j: log_offset[j] + step[j] for j in range(N)}
        if max(abs(s) for s in step.values()) < calibration_tol:
            break

    # Confirm on an INDEPENDENT stream. The offsets were fitted on the pilot
    # trajectory, so re-reading them there is circular; a target that is off by
    # more than the tolerance on fresh shocks has not converged, it has fitted.
    #
    # calibration_check_tol is a DIVERGENCE GUARD, not a bias bound. At the true
    # offsets, log E[sigma^2] on a finite pilot still carries Monte Carlo error,
    # and the scale process is strongly autocorrelated, so the effective sample
    # is far below calibration_T: the residual sits near 0.04-0.06 at in-degree
    # 1-3 and iterating cannot drive it to zero. The tolerance catches the
    # regime where no fixed point is reached at all -- at in-degree 5 the
    # multiplicative recursion is near-explosive, the residual runs to 2.1 and
    # realised E[sigma^2] reaches 9.9. What makes the benchmark valid is that
    # the error does not grow SYSTEMATICALLY with in-degree: mean m2 is ~1.02
    # to 1.07 across the degrees that survive, against 0.958/0.806/0.628/0.149
    # for degree 1/2/3/5 under a single calibration pass.
    Cv = _simulate(check_rng, log_offset, n_steps=Tc)
    if not np.all(np.isfinite(Cv)):
        from .synthetic_datasets import ScaleCalibrationSCPError

        raise ScaleCalibrationSCPError(
            "scale calibration produced a non-finite validation trajectory; "
            "the scale coefficients give an explosive multiplicative recursion"
        )
    else:
        lm2v = _log_m2(Cv, log_offset, Tc)
        worst = max(abs(v) for v in lm2v.values())
        if not np.isfinite(worst) or worst > calibration_check_tol:
            # Deferred: synthetic_datasets imports this module at load time.
            from .synthetic_datasets import ScaleCalibrationSCPError

            raise ScaleCalibrationSCPError(
                "scale calibration did not converge: worst |log E[sigma^2]| = "
                f"{worst:.4f} on an independent pilot (tolerance "
                f"{calibration_check_tol})"
            )

    out = _simulate(rng, log_offset)[burn_in:]
    return (out, dict(log_offset)) if return_offsets else out


def _get_minmax_lag(links):
    """Helper function to retrieve tau_min and tau_max from links."""

    N = len(links)

    # Get maximum time lag
    min_lag = np.inf
    max_lag = 0
    for j in range(N):
        for link_props in links[j]:
            if len(link_props) > 2:
                var, lag = link_props[0]
                coeff = link_props[1]
                # func = link_props[2]
                if not isinstance(coeff, float) or coeff != 0.0:
                    min_lag = min(min_lag, abs(lag))
                    max_lag = max(max_lag, abs(lag))
            else:
                var, lag = link_props
                min_lag = min(min_lag, abs(lag))
                max_lag = max(max_lag, abs(lag))

    return min_lag, max_lag


# def _get_parents(links, exclude_contemp=False):
#     """Helper function to parents from links
#     """

#     N = len(links)

#     # Get maximum time lag
#     parents = {}
#     for j in range(N):
#         parents[j] = []
#         for link_props in links[j]:
#             var, lag = link_props[0]
#             coeff = link_props[1]
#             # func = link_props[2]
#             if coeff != 0.:
#                 if not (exclude_contemp and lag == 0):
#                     parents[j].append((var, lag))

#     return parents

# def _get_children(parents):
#     """Helper function to children from parents
#     """

#     N = len(parents)
#     children = dict([(j, []) for j in range(N)])

#     for j in range(N):
#         for par in parents[j]:
#             i, tau = par
#             children[i].append((j, abs(tau)))

#     return children


def links_to_graph(links, tau_max=None):
    """Helper function to convert dictionary of links to graph array format.

    Parameters
    ----------
    links : dict
        Dictionary of form {0:[((0, -1), coeff, func), ...], 1:[...], ...}.
        Also format {0:[(0, -1), ...], 1:[...], ...} is allowed.
    tau_max : int or None
        Maximum lag. If None, the maximum lag in links is used.

    Returns
    -------
    graph : array of shape (N, N, tau_max+1)
        Matrix format of graph with 1 for true links and 0 else.
    """
    N = len(links)

    # Get maximum time lag
    min_lag, max_lag = _get_minmax_lag(links)

    # Set maximum lag
    if tau_max is None:
        tau_max = max_lag
    else:
        if max_lag > tau_max:
            raise ValueError(
                "tau_max is smaller than maximum lag = %d "
                "found in links, use tau_max=None or larger "
                "value" % max_lag
            )

    graph = np.zeros((N, N, tau_max + 1), dtype="<U3")
    for j in links.keys():
        for link_props in links[j]:
            if len(link_props) > 2:
                var, lag = link_props[0]
                coeff = link_props[1]
                if coeff != 0.0:
                    graph[var, j, abs(lag)] = "-->"
                    if lag == 0:
                        graph[j, var, 0] = "<--"
            else:
                var, lag = link_props
                graph[var, j, abs(lag)] = "-->"
                if lag == 0:
                    graph[j, var, 0] = "<--"

    return graph


def dag_to_links(dag):
    """Helper function to convert DAG graph to dictionary of parents.

    Parameters
    ----------
    dag : array of shape (N, N, tau_max+1)
        Matrix format of graph in string format. Must be DAG.

    Returns
    -------
    parents : dict
        Dictionary of form {0:[(0, -1), ...], 1:[...], ...}.
    """
    N = dag.shape[0]

    parents = dict([(j, []) for j in range(N)])

    if np.any(dag == "o-o") or np.any(dag == "x-x"):
        raise ValueError("graph must be DAG.")

    for i, j, tau in zip(*np.where(dag == "-->")):
        parents[j].append((i, -tau))

    return parents


def check_link_budget(N, L, max_lag, n_name="N", l_name="L", default_note=""):
    """Raise ``ValueError`` unless ``N`` variables can hold ``L`` cross links.

    The limit of :func:`generate_structural_causal_process`: ``N(N-1)`` links
    (one per ordered pair), or ``N(N-1)/2`` acyclic lag-0 links when
    ``max_lag=0``, whatever ``contemp_fraction`` is. ``n_name`` and ``l_name``
    name the two counts in the message, so a wrapper can report its own
    parameter names; ``default_note`` is appended to the too-many-links message
    only (for example, to say the count came from a default).
    """
    if L < 0:
        raise ValueError(f"{l_name} must be >= 0, got {L}.")
    if max_lag == 0:
        max_links = N * (N - 1) // 2
        detail = f"at most {max_links} acyclic lag-0 links with max_lag=0"
    else:
        max_links = N * (N - 1)
        detail = f"at most {max_links} cross links"
    if L > max_links:
        raise ValueError(
            f"{l_name}={L} cross links requested, but {n_name}={N} variables "
            f"allow {detail}.{default_note}"
        )


def generate_structural_causal_process(
    N=2,
    L=1,
    dependency_funcs=["lin"],
    dependency_coeffs=[-0.5, 0.5],
    auto_coeffs=[0.5, 0.7],
    contemp_fraction=0.0,
    max_lag=1,
    noise_dists=["gaussian"],
    noise_means=[0.0],
    noise_sigmas=[0.5, 2.0],
    noise_seed=None,
    seed=None,
):
    """Randomly generates a structural causal process based on input characteristics.

    The process has the form

    .. math:: X^j_t = \\eta^j_t + a^j X^j_{t-1} + \\sum_{X^i_{t-\\tau}\\in pa(X^j_t)}
              c^i_{\\tau} f^i_{\\tau}(X^i_{t-\\tau})

    where ``j = 1, ..., N``. Here the properties of :math:`\\eta^j_t` are
    randomly drawn from the noise parameters (see below), :math:`pa
    (X^j_t)` are the causal parents drawn randomly such that in total ``L``
    links occur out of which ``contemp_fraction`` are contemporaneous and
    their time lags are drawn from ``[0 or 1..max_lag]``, the
    coefficients :math:`c^i_{\\tau}` are drawn from
    ``dependency_coeffs``, :math:`a^j` are drawn from ``auto_coeffs``,
    and :math:`f^i_{\\tau}` are drawn from ``dependency_funcs``.

    The returned dictionary links has the format
    ``{0:[((i, -tau), coeff, func),...], 1:[...], ...}``
    where ``func`` can be an arbitrary (nonlinear) function provided
    as a python callable with one argument and coeff is the multiplication
    factor. The noise distributions of :math:`\\eta^j` are returned in
    ``noises``, see specifics below.

    The process might be non-stationary. In case of asymptotically linear
    dependency functions and no contemporaneous links this can be checked with
    ``check_stationarity(...)``. Otherwise check by generating a large sample
    and test for np.inf.

    Parameters
    ----------
    N : int
        Number of variables.
    L : int
        Number of cross-links between two different variables, whatever
        ``contemp_fraction`` is. Raises ``ValueError`` if ``N`` variables
        cannot hold ``L`` distinct links (``N(N-1)`` ordered pairs, or
        ``N(N-1)/2`` acyclic lag-0 links when ``max_lag=0``). Links whose
        drawn coefficient is zero are dropped.
    dependency_funcs : list
        Mechanisms a cross-link draws from, uniformly (repeat an entry to
        weight it). Each entry is stored as given in the link's ``func`` slot,
        so use mechanism names that ``structural_causal_process``'s
        ``func_map`` defines (e.g. ``"lin"``).
    dependency_coeffs : list
        List of floats from which the coupling coefficients are randomly drawn.
    auto_coeffs : list
        List of floats from which the lag-1 autodependencies are randomly drawn.
    contemp_fraction : float [0., 1]
        Fraction of the L links that are contemporaneous (lag zero),
        rounded down and capped at ``N(N-1)/2``; the remaining links are
        lagged. Set to 1 when ``max_lag=0``.
    max_lag : int
        Maximum lag from which the time lags of links are drawn.
    noise_dists : list
        List of noise functions. Either in
        {'gaussian', 'weibull', 'uniform'} or user-specified, in which case
        it must be parametrized just by the size parameter. E.g. def beta
        (T): return np.random.beta(a=1, b=0.5, T)
    noise_means : list
        Noise mean. Only used for noise in {'gaussian', 'weibull', 'uniform'}.
    noise_sigmas : list
        Noise standard deviation. Only used for noise in {'gaussian', 'weibull', 'uniform'}.
    seed : int
        Random seed to draw the above random functions from.
    noise_seed : int
        Random seed for noise function random generator.

    Returns
    -------
    links : dict
        Dictionary of form {0:[((0, -1), coeff, func), ...], 1:[...], ...}.
    noises : list
        List of N noise functions to call by noise(T) where T is the time series length.
    """

    # Init random states
    random_state = np.random.RandomState(seed)
    random_state_noise = np.random.RandomState(noise_seed)

    # def linear_func(x): return x
    # def nonlinear(x): return (x + 5. * x**2 * np.exp(-x**2 / 20.))

    # Outside [0, 1] the lag-0 or lagged share goes negative and slices from
    # the end, selecting nearly every pair (N=4, L=3, 1.5 gave 11 links).
    if not 0.0 <= contemp_fraction <= 1.0:
        raise ValueError(f"contemp_fraction must be in [0, 1], got {contemp_fraction}.")
    if max_lag == 0:
        contemp_fraction = 1.0

    # The total cross-link budget is L whatever contemp_fraction is. Only the
    # contemporaneous share is capped, at one acyclic lag-0 edge per unordered
    # pair; the rest are lagged links over the ordered pairs not already used
    # contemporaneously. A negative L would slice from the end and select
    # nearly every pair.
    check_link_budget(N, L, max_lag)
    n_unordered = N * (N - 1) // 2
    L_contemp = min(int(contemp_fraction * L), n_unordered)
    L_lagged = L - L_contemp

    # Random order
    causal_order = list(random_state.permutation(N))

    # Init link dict
    links = dict([(i, []) for i in range(N)])

    # Generate auto-dependencies at lag 1
    if max_lag > 0:
        for i in causal_order:
            a = random_state.choice(auto_coeffs)
            if a != 0.0:
                links[i].append(((int(i), -1), float(a), "lin"))

    # Non-cyclic contemp random pairs of links such that
    # index of cause < index of effect
    # Take up to (!) L_contemp links
    ordered_pairs = list(itertools.combinations(range(N), 2))
    random_state.shuffle(ordered_pairs)
    contemp_links = [
        (causal_order[pair[0]], causal_order[pair[1]])
        for pair in ordered_pairs[:L_contemp]
    ]

    # Possibly cyclic lagged random pairs of links
    # where we remove already chosen contemp links
    # Take up to (!) L_contemp links
    unordered_pairs = list(itertools.permutations(range(N), 2))
    unordered_pairs = list(set(unordered_pairs) - set(ordered_pairs[:L_contemp]))
    random_state.shuffle(unordered_pairs)
    lagged_links = [
        (causal_order[pair[0]], causal_order[pair[1]])
        for pair in unordered_pairs[:L_lagged]
    ]

    chosen_links = lagged_links + contemp_links

    # Populate links
    for i, j in chosen_links:
        # Choose lag
        if (i, j) in contemp_links:
            tau = 0
        else:
            tau = int(random_state.randint(1, max_lag + 1))

        # Choose dependency
        c = float(random_state.choice(dependency_coeffs))
        if c != 0:
            func = random_state.choice(dependency_funcs)
            # if func == 'linear':
            #     func = linear
            # elif func == 'nonlinear':
            #     func = nonlinear

            links[j].append(((int(i), -tau), c, func))

    # Now generate noise functions
    # Either choose among pre-defined noise types or supply your own
    class NoiseModel:
        def __init__(self, mean=0.0, sigma=1.0):
            self.mean = mean
            self.sigma = sigma

        def gaussian(self, T):
            # Get zero-mean unit variance gaussian distribution
            return self.mean + self.sigma * random_state_noise.randn(T)

        def weibull(self, T):
            # Get zero-mean sigma variance weibull distribution
            a = 2
            mean = scipy.special.gamma(1.0 / a + 1)
            variance = (
                scipy.special.gamma(2.0 / a + 1) - scipy.special.gamma(1.0 / a + 1) ** 2
            )
            return self.mean + self.sigma * (
                random_state_noise.weibull(a=a, size=T) - mean
            ) / np.sqrt(variance)

        def uniform(self, T):
            # Get zero-mean sigma variance uniform distribution
            mean = 0.5
            variance = 1.0 / 12.0
            return self.mean + self.sigma * (
                random_state_noise.uniform(size=T) - mean
            ) / np.sqrt(variance)

    noises = []
    for j in links:
        noise_dist = random_state.choice(noise_dists)
        noise_mean = random_state.choice(noise_means)
        noise_sigma = random_state.choice(noise_sigmas)

        if noise_dist in ["gaussian", "weibull", "uniform"]:
            noise = getattr(NoiseModel(mean=noise_mean, sigma=noise_sigma), noise_dist)
        else:
            noise = noise_dist

        noises.append(noise)

    return links, noises


def check_stationarity(links):
    """Returns whether the linear part of the process is stationary.

    True if every eigenvalue of the VAR companion matrix built from the
    lagged coefficients has modulus below 1. Assumes an at least
    asymptotically linear vector autoregressive process without
    contemporaneous links (lag-0 links are ignored).

    Parameters
    ----------
    links : dict
        Dictionary of form {0:[((0, -1), coeff, func), ...], 1:[...], ...}.
        The ``coeff`` and ``func`` entries are required.

    Returns
    -------
    stationary : bool
        True if VAR process is stationary.
    """

    N = len(links)
    # Check parameters
    max_lag = 0

    for j in range(N):
        for link_props in links[j]:
            var, lag = link_props[0]
            # coeff = link_props[1]
            # coupling = link_props[2]

            max_lag = max(max_lag, abs(lag))

    graph = np.zeros((N, N, max_lag))
    couplings = []

    for j in range(N):
        for link_props in links[j]:
            var, lag = link_props[0]
            coeff = link_props[1]
            coupling = link_props[2]
            if abs(lag) > 0:
                graph[j, var, abs(lag) - 1] = coeff
            couplings.append(coupling)

    stabmat = np.zeros((N * max_lag, N * max_lag))
    index = 0

    for i in range(0, N * max_lag, N):
        stabmat[:N, i : i + N] = graph[:, :, index]
        if index < max_lag - 1:
            stabmat[i + N : i + 2 * N, i : i + N] = np.identity(N)
        index += 1

    eig = np.linalg.eig(stabmat)[0]

    if np.all(np.abs(eig) < 1.0):
        stationary = True
    else:
        stationary = False

    return stationary


if __name__ == "__main__":
    # Generate some time series from a structural causal process
    def lin_f(x):
        return x

    def nonlin_f(x):
        return x + 5.0 * x**2 * np.exp(-(x**2) / 20.0)

    links, noises = generate_structural_causal_process()

    data, nonstat = structural_causal_process(links, T=100, noises=noises)
    print(data)
