import numpy as np
import pandas as pd
from  sklearn.cluster import DBSCAN


def extract_underwater_data(las_df, water_bound_percentile=5):
    """
    Based on the SVB processing (Schwarz et al., 2017 - https://doi.org/10.1007/s41064-017-0018-z) the point cloud has a 
    water surface attribute from which the water surface can be extracted and thus all underwater data. Here planarity is 
    assumed for the water surface, as the study site was limited to small ponds.

    Extracts all the points below the water surface and then applies clustering (DBSCAN) to remove remaining outliers.

    Args:
        las_df (pd.DataFrame): The pandas DataFrame of the las point cloud.

    Returns:
        pd.DataFrame: The point cloud DataFrame consisting of only the points below the water surface. 
    """

    # get mean height of water surface (water should be level)
    upper_bound_water = np.percentile(las_df[las_df["SurfaceClassification"] == 1][["x", "y", "z"]].values.T[2], water_bound_percentile)

    # remove everything above water level and outliers below ground
    las_df = las_df[las_df["z"] < upper_bound_water]

    # rcluster data with 1m distance
    labels = DBSCAN(eps=1).fit(las_df[["x", "y"]]).labels_

    # select biggest cluster
    values, counts = np.unique(labels, return_counts=True)
    largest_cluster = values[np.argmax(counts)]

    # remove all but the biggest cluster
    las_df = las_df[labels == largest_cluster]

    return las_df


def extract_water_surface(las_df):
    """
    Get all points of the water surface.

    Args:
         las_df (pd.DataFrame): The pandas DataFrame of the las point cloud.
    
        Returns:
        pd.DataFrame: The dataframe with only the water surface points.
    """


    return las_df[las_df["SurfaceClassification"] == 1][["x", "y", "z", "SurfaceClassification"]]