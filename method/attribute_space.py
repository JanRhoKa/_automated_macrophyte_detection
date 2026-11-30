import numpy as np
import pandas as pd

from scipy.spatial import ConvexHull
from sklearn.neighbors import NearestNeighbors

# get calculate umbrella curvature
def get_curvature(point, neighbor, normal):
    """
        Umbrella curvature as described in:
        https://doi.org/10.1016/j.protcy.2013.12.497

    Args:
        point (np.array(float, float, float)): A numpy array the x, y and z coordinates of the point for which the curvature should be computed.
        neighbor (np.array((float, float, float), ...)): A numpy array of dimension 50 x 3, containing all the coordinates of the n-neighbors of the given point.
        normal (np.array(float, float, float)): The normal vector of the point being analyzed.

    Returns:
        float: Returns the umbrella curvature of the current point and its neighborhood.
    """

    return np.abs(np.dot((neighbor - point) / np.linalg.norm(neighbor - point), normal))


def calculate_umbrella_curvature(las_df, NEIGHBORHOOD=10):
    """
        Calculate the umbrella curvature for each point.

    Args:
        las_df (pd.DataFrame): A pandas Dataframe containing alle the information of the current dataset.
        NEIGHBORHOOD (int)      : Integer determining the size of the neighborhood.

    Returns:
        List[float, ...]: A list of float values of the same length as the input number of points. 
            Each value is the umbrella curvature corresponding to the point with the same index.
    """

    # get coordinates and normal vecotr for all points 
    coordinates = np.array([las_df["x"], las_df["y"], las_df["z"]]).T
    normal_vectors = np.array([las_df["NormalX"], las_df["NormalY"], las_df["NormalZ"]]).T

    # get all nearest neighbors (8 defined in the Umbrella curvature paper)
    nbrs = NearestNeighbors(n_neighbors=NEIGHBORHOOD).fit(coordinates)
    _, indices = nbrs.kneighbors(coordinates)

    # get umbrella curvature for all points 
    curvature_list = []
    for point_index, indices_neighbors in enumerate(indices):
        
        # get point coordinates and normal for current point 
        point = coordinates[point_index]
        normal = normal_vectors[point_index]

        # get point coordinates
        indices_neighbors = [point_n for point_n in indices_neighbors if point_n != point_index]
        neighborhood_point = np.array([coordinates[i] for i in indices_neighbors])

        # get the individual curvature for each point and by summation get the umbrella curvature
        curvature = np.sum([get_curvature(point, coordinates, normal) for coordinates in neighborhood_point])
        curvature_list.append(curvature)

    return curvature_list


def calculate_volume_neighborhood(las_df, NEIGHBORHOOD=10):
    """
        Calculate the convex hull for each point (n_neighbors=10) and returns the volume of the created convex hull.

    Args:
        las_df (pd.DataFrame): A pandas Dataframe containing alle the information of the current dataset.
        NEIGHBORHOOD (int)      : Integer determining the size of the neighborhood.
    Returns:
        List[float, ...]: A list of float values of the same length as the input number of points. 
            Each value is the volume of the convex hull of each point and its neighborhood.
    """
    
    # get coordinates and normal vecotr for all points 
    coordinates = np.array([las_df["x"], las_df["y"], las_df["z"]]).T

    # get all nearest neighbors (8 as defined in the Umbrella curvature paper)
    nbrs = NearestNeighbors(n_neighbors=NEIGHBORHOOD).fit(coordinates)
    _, indices = nbrs.kneighbors(coordinates)

    
    volume_list = []
    for indices_neighbors in indices:
        
        # get points in neighborhood
        neighborhood = [coordinates[i] for i in indices_neighbors]

        # calculate the volume of the convex hull
        try:
            volume =  ConvexHull(neighborhood).volume
        except:
            volume = 0
        volume_list.append(volume)

    return volume_list


def calculate_entropy(las_df):
    """
        Calculate entropy as mentioned in DOI:10.3390/rs9040355

    Args:
        las_df (pd.DataFrame): A pandas Dataframe containing alle the information of the current dataset.

    Returns:
        np.array: The entropy values for each point in the same order as the df.
    """

    # calculate entropy as mentioned in DOI:10.3390/rs9040355
    entropy_1 = -las_df["NormalEigenvalue1"].values * np.log(las_df["NormalEigenvalue1"].values) 
    entropy_2 = -las_df["NormalEigenvalue2"].values * np.log(las_df["NormalEigenvalue2"].values) 
    entropy_3 = -las_df["NormalEigenvalue3"].values * np.log(las_df["NormalEigenvalue3"].values) 

    entropy = entropy_1 + entropy_2 + entropy_3

    return entropy


def get_attribute_space_dataframe(las_df):
    """_summary_

    Args:
        las_df (pd.DataFrame): Pandas dataframe of the las point cloud

    Returns:
        pd.DataFrame: With all the features selected for later dimensional reduction.
    """

    # create df for first round of umap projection; drop all non relevant parameters
    attribute_space_df = pd.DataFrame()

    # coordinates
    attribute_space_df["x"] = las_df["x"].values
    attribute_space_df["y"] = las_df["y"].values
    attribute_space_df["z"] = las_df["z"].values

    # eigenvalues
    attribute_space_df["NormalSigma0"] = las_df["NormalSigma0"].values
    attribute_space_df["Eigenvalue1"] = las_df["NormalEigenvalue1"].values
    attribute_space_df["Eigenvalue2"] = las_df["NormalEigenvalue2"].values
    attribute_space_df["Eigenvalue3"] = las_df["NormalEigenvalue3"].values
    
    # radiometric
    attribute_space_df["Amplitude"] = las_df["Amplitude"].values
    attribute_space_df["Reflectance"] = las_df["Reflectance"].values

    # geometric
    attribute_space_df["Volume"] = calculate_volume_neighborhood(las_df)
    attribute_space_df["UmbrellaCurvature"] = calculate_umbrella_curvature(las_df)
    attribute_space_df["NormalPlaneOffset"] = las_df["NormalPlaneOffset"].values

    # eigenvalue based
    attribute_space_df["Entropy"] = calculate_entropy(las_df)
    attribute_space_df["Sphericity"] =  las_df["NormalEigenvalue3"].values /  las_df["NormalEigenvalue1"].values


    return attribute_space_df