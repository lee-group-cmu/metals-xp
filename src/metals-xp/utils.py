import numpy as np
import pandas as pd
import os
import sys
from typing import List, Dict, Union, Optional
import warnings

import torch
import alphashape

from torch.distributions import Distribution, Independent, Uniform

from sbi.utils import get_kde, process_prior
from sbi.inference import FMPE, NPE, NPSE

from scipy.spatial import cKDTree

from gaiaxpy.core.config import load_xpmerge_from_xml, load_xpsampling_from_xmls

def setup_paths(notebook: bool = False) -> Dict[str, str]:
    """
    Create dictionary of file paths for data, output, and figures.

    Parameters
    ----------
    notebook : bool
        Set path for use in Jupyter notebook or script.

    Returns
    -------
     : dict
        Dictionary of file paths for data, out, assets, and figures
    """
    # requires "../milkyjay/folder/file_with_call.py" to work
    if notebook == False:
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    elif notebook == True:
        base_path = os.path.dirname(os.getcwd())
    return {
        "data": os.path.join(base_path, "data"),
        "processed_data": os.path.join(base_path, "processed_data"),
        "assets": os.path.join(base_path, "assets"),
        "figures": os.path.join(base_path, "figures")
    }

def get_eval_grid(y_eval: Union[np.ndarray, torch.Tensor],
                  evaluation_grid_size: int,
                  method: str = "cartesian",
                  alpha: float = 0.01,
                  subsample_size: Optional[int] = None,
                  random_seed: int = 42) -> np.ndarray:
    """
    Generate an evaluation grid within the region defined by the input data.
    
    The grid can be generated using one of several methods:
    
        - "bounding_box": Simple uniform sampling within the min/max bounds of each parameter.
                         No shape filtering applied. Fast and reliable.
        - "cartesian": A regular Cartesian grid is generated over the bounding box
                       of the data and then filtered using the alpha shape. If the
                       resulting number of points exceeds evaluation_grid_size, a random
                       subset is selected; if it is too few, additional random points are
                       added until the target is met.
        - "random": Points are sampled uniformly at random within the bounding box until
                    evaluation_grid_size points inside the alpha shape are obtained.
    
    Parameters
    ----------
    y_eval : Union[np.ndarray, torch.Tensor]
        2D array (or tensor) of evaluation data points (e.g., features) that define the region.
        Shape: (n_samples, n_features)
    evaluation_grid_size : int
        Desired number of grid points.
    method : str, optional
        Method to generate the grid. Options: "bounding_box", "cartesian", or "random". 
        Default is "cartesian".
    alpha : float, optional
        Alpha parameter for the alpha shape algorithm determining the concavity of the shape.
        Only used for "cartesian" and "random" methods. Default is 0.01.
    subsample_size : Optional[int], optional
        If provided, subsample the evaluation data to this size before computing alpha shape.
        Only used for "cartesian" and "random" methods.
    random_seed : int, optional
        Random seed for reproducibility. Default is 42.
    
    Returns
    -------
    np.ndarray
        Array of shape (evaluation_grid_size, n_features) containing the grid points.
    """
    # Ensure input is a numpy array
    if isinstance(y_eval, torch.Tensor):
        y_eval = y_eval.numpy()
    y_eval = np.asarray(y_eval)
    
    # Determine the number of parameters (dimensions)
    poi_dim = y_eval.shape[1]
    
    # Calculate the bounding box for the evaluation data
    mins = np.min(y_eval, axis=0)
    maxs = np.max(y_eval, axis=0)
    
    # BOUNDING BOX METHOD - Simple and fast
    if method.lower() == "bounding_box":
        np.random.seed(random_seed)
        # Generate uniform random samples within the bounding box
        grid_points = np.random.uniform(
            low=mins,
            high=maxs,
            size=(evaluation_grid_size, poi_dim)
        )
        return grid_points
    
    # For other methods, we need the alpha shape
    # assist with runtime
    if subsample_size is not None and y_eval.shape[0] > subsample_size:
        np.random.seed(random_seed)
        indices = np.random.choice(y_eval.shape[0], subsample_size, replace=False)
        y_eval_subsample = y_eval[indices]
    else:
        y_eval_subsample = y_eval
    
    # Compute the alpha shape from the evaluation data
    alpha_shape_obj = alphashape.alphashape(y_eval_subsample, alpha)
    
    # Check if alphashape failed (returns a set instead of a shape)
    use_alphashape = True
    if isinstance(alpha_shape_obj, set):
        print(f"Warning: alphashape with alpha={alpha} returned a set instead of a valid shape.")
        print("This typically means the alpha parameter is too small for the data distribution.")
        print("Falling back to bounding box method (no shape filtering).")
        use_alphashape = False
    
    grid_points = []  # will store accepted points
    
    if method.lower() == "cartesian":
        # Determine grid resolution along each axis
        grid_size_per_axis = int(np.ceil(evaluation_grid_size ** (1/poi_dim)))
        # Create equally spaced values for each dimension
        grids = [np.linspace(mins[d], maxs[d], grid_size_per_axis) for d in range(poi_dim)]
        # Generate the Cartesian product via meshgrid
        mesh = np.meshgrid(*grids)
        # Flatten the meshgrid into a list of candidate points
        candidate_points = np.vstack([m.flatten() for m in mesh]).T
        
        # Filter candidates: accept points inside the alpha shape (if valid)
        if use_alphashape:
            for pt in candidate_points:
                candidate = pt.reshape(1, -1)
                if alpha_shape_obj.contains(candidate):
                    grid_points.append(pt.tolist())
            grid_points = np.array(grid_points)
        else:
            # If alphashape failed, use all candidate points
            grid_points = candidate_points
        
        # Adjust the grid size:
        np.random.seed(random_seed)
        if grid_points.shape[0] > evaluation_grid_size:
            # If too many, randomly select the required number of points
            indices = np.random.choice(grid_points.shape[0], evaluation_grid_size, replace=False)
            grid_points = grid_points[indices]
        elif grid_points.shape[0] < evaluation_grid_size:
            # If too few, supplement with additional random points
            additional_points = []
            max_attempts = evaluation_grid_size * 100  # Prevent infinite loop
            attempts = 0
            while grid_points.shape[0] + len(additional_points) < evaluation_grid_size and attempts < max_attempts:
                rand_pt = np.array([np.random.uniform(mins[d], maxs[d]) for d in range(poi_dim)])
                if use_alphashape:
                    candidate = rand_pt.reshape(1, -1)
                    if alpha_shape_obj.contains(candidate):
                        additional_points.append(rand_pt.tolist())
                else:
                    # If no alphashape, accept all random points
                    additional_points.append(rand_pt.tolist())
                attempts += 1
            
            if additional_points:
                additional_points = np.array(additional_points)
                grid_points = np.concatenate([grid_points, additional_points], axis=0)
            
            # Final trim if we overshot
            if grid_points.shape[0] > evaluation_grid_size:
                grid_points = grid_points[:evaluation_grid_size]
    
    elif method.lower() == "random":
        np.random.seed(random_seed)
        # Continuously sample random points until the desired count is reached
        max_attempts = evaluation_grid_size * 100  # Prevent infinite loop
        attempts = 0
        while len(grid_points) < evaluation_grid_size and attempts < max_attempts:
            rand_pt = np.array([np.random.uniform(mins[d], maxs[d]) for d in range(poi_dim)])
            if use_alphashape:
                candidate = rand_pt.reshape(1, -1)
                if alpha_shape_obj.contains(candidate):
                    grid_points.append(rand_pt.tolist())
            else:
                # If no alphashape, accept all random points
                grid_points.append(rand_pt.tolist())
            attempts += 1
        
        grid_points = np.array(grid_points)
        
        # Handle case where we couldn't get enough points
        if grid_points.shape[0] < evaluation_grid_size:
            print(f"Warning: Could only generate {grid_points.shape[0]} points instead of {evaluation_grid_size}")
    
    else:
        raise ValueError("Method must be 'bounding_box', 'cartesian', or 'random'.")
    
    return grid_points