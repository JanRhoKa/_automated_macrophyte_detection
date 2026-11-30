import numpy as np
import igraph as ig

from sklearn.neighbors import NearestNeighbors

def label_propagation_with_knn(las_df, fixed_label, NEIGHBORHOOD=10):
    """
    Uses community label propagation to expend the vegetation labels to the further points vegetation points.

    Args:
        las_df (pd.DataFrame):  The pandas DataFrame of the las point cloud.
        fixed_label (str, optional): The labels that should be propagated. 
        NEIGHBORHOOD (int, optional): The neighborhood radius on which basis the nearest neighbor graph is build. 
            Defaults to 10.

    Returns:
        list: The labels after propagation.
    """

    len_df = len(las_df)

    # get coordinates and normal vector for all points 
    coordinates = np.array([las_df["x"], las_df["y"], las_df["z"]]).T

    # get all nearest neighbors for each point 
    nbrs = NearestNeighbors(n_neighbors=NEIGHBORHOOD).fit(coordinates)
    _, indices_neighborhood = nbrs.kneighbors(coordinates)

    distances = []
    for i, indices_neighbors in enumerate(indices_neighborhood):

        # get nearest neighborhood coordinates
        neighborhood = [coordinates[i] for i in indices_neighbors]
        neighborhood = np.array(neighborhood)

        # get the radius / maximum distance of those points
        local_radius = np.linalg.norm(neighborhood - coordinates[i], axis=1)
        distances.append(local_radius)

    edge_list = []
    for i, indices_neighbors in enumerate(indices_neighborhood):
        for neighbor in indices_neighbors:
            edge_list.append((i, neighbor))

    # construct neighborhood graph
    g = ig.Graph(n=len_df, edges=edge_list, edge_attrs={'weight': np.array(distances).flatten()})


    improved_labels = g.community_label_propagation(fixed=fixed_label == 1, 
                                        weights="weight", initial=fixed_label).membership
    
    return improved_labels