import umap
import numpy as np

from scipy.linalg import lstsq

from sklearn.cluster import DBSCAN, SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def run_umap_and_clustering(attribute_space_df, cluster_resolution=0.045, min_cluster_size=750):
    """
    Applies UMAP dimensional reduction and DBSCAN clustering to the feature space of the attribute_space_df.

    Args:
        attribute_space_df (pd.DataFrame): The attribute dataframe from the attribute_space.py script.
        cluster_resolution (float, optional): The value used to cluster the umap projection. Defaults to 0.045.
        min_cluster_size (int, optional): Min size of each cluster extracted. Defaults to 750.

    Returns:
        (list, [x, y]): Returns the cluster labels and the UMAP embedding
    """

    # initalize umap
    reducer = umap.UMAP(random_state=42)

    # run data transformation to adjust differences in mean and std in all datasets
    data = StandardScaler().fit_transform(np.nan_to_num(attribute_space_df, 0))

    # get umap embedding    
    embedding = reducer.fit_transform(data)

    # cluster the embedding
    labels = DBSCAN(eps=cluster_resolution).fit(embedding).labels_

    # get unqiue labels and counts
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    
    cluster_index = 0
    selected_clusters_list = []
    for index_label, label in enumerate(unique_labels): 

        # assign outliers no color 
        if label == -1:
            selected_clusters_list.append(np.nan)

        # remove small subclusters 
        elif label_counts[index_label] < min_cluster_size:
            selected_clusters_list.append(np.nan)

        # assign each cluster of sufficient size a color
        else:
            selected_clusters_list.append(cluster_index)
            cluster_index += 1

    # create dictionary for clustering labels
    label_dict = dict(zip(unique_labels, selected_clusters_list))
    final_umap_clustes = [label_dict[label] for label in labels]

    return final_umap_clustes, embedding



def fit_plane_to_clusters(las_df, cluster_labels):
    """
    Fits a plane to each cluster and outputs the clusters with higher than mean residual as vegetation clusters.

    Args:
        las_df (pd.DataFrame): The pandas DataFrame of the las point cloud.
        cluster_labels (list): List of cluster labels (e.g. from the UMAP clustering)

    Returns:
        (list, list): Returns a list with potential clustering labels and a list of the residual for each point.
    """

    # get coordinates and normal vector for all points 
    coordinates = np.array([las_df["x"], las_df["y"], las_df["z"]]).T

    # remove potential nans from clustering
    clusters = np.nan_to_num(cluster_labels, nan=-1)

    residual_list = []
    for cluster_label in np.unique(clusters):

        # if outlier set negative residual
        if cluster_label == -1:
            residual = [-1]

        # else fit a plane to the cluster
        else:

            # get point coordinates of the cluster
            points = [coordinates[i] for i, label in enumerate(clusters) if label == cluster_label]
            points = np.array(points)

            # initialize fitting of the plane
            plane_fitting_matrix, plane_fitting_vector = [], []
            for i in range(len(points.T[0])):
                plane_fitting_matrix.append([points.T[0][i], points.T[1][i], 1])
                plane_fitting_vector.append(points.T[2][i])

            vector = np.matrix(plane_fitting_vector).T
            matrix = np.matrix(plane_fitting_matrix)

            # fit plane and get the residual of the plane fit (distance of the points to the plain)
            _, residual, _, _ = lstsq(matrix, vector)

        # collect residual of the cluster
        residual_list.append(residual)

    # match point and residuals across the dataframe
    residual_dict = dict(zip(np.unique(clusters), residual_list))
    residual_all_points = [residual_dict[label][0] if len(residual_dict[label]) > 0 else np.nan for label in clusters]

    # separate ground from vegetation with the residual values of the previous plane fitting
    threshold_vegetation = np.mean(residual_all_points)
    potential_vegetation_classification = [1 if res > threshold_vegetation else 0 for res in residual_all_points]

    return potential_vegetation_classification, residual_all_points
