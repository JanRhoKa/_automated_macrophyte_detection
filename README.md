# Macrophyte detection with bathymetric LiDAR – Applications of high-dimensional data analysis for submerged ecosystems

Method used in the study "Macrophyte detection with bathymetric LiDAR – Applications of high-dimensional data analysis for submerged ecosystems" (Rhomberg-Kauert et al., 2024).

## Study Abstract

Automatic detection and classification of point clouds is a research topic of wide interest, as manual annotation of individual points is time consuming and inefficient for large surveys. This also holds for the emerging field of submerged vegetation detection, surveyed by bathymetric LiDAR. In the point clouds generated, current best practices perform sub-optimally in extracting vegetation data. To date, only a modest number of methodologies have been proposed to overcome this problem and furthermore only briefly discuss their findings in an extensive evaluation with annotated data. In contrast to the domain of sonar, where the practice of feature selection and comparison to annotated data has been well established over the last decades. This study proposes a similar methodology based on high-dimensional data analysis and clustering that is commonly deployed in other fields of research. In addition to the method, two datasets are presented for a detailed comparison to manually annotated data, in which the method performed at a mean precision score of 0.70 to 0.86, for all manual annotations. This demonstrates that the method is able to detect aquatic vegetation based on its structural characteristics of the bathymetric LiDAR point cloud, yielding results that are comparable to those obtained through manual annotation. In conclusion, the method presents an alternative workflow to current best practices and improves automated vegetation detection through the application of high dimensional data analysis.

## Graphical Abstract

<img width="1048" height="551" alt="image" src="https://github.com/user-attachments/assets/2243dcac-6d43-4430-b741-d9eb25c0529d" />


## Context and methodology

To run the notebooks and the provided code of the method, the following folder structure has to be implemented after downloading the files hosted at (reference will be added one DOI is assigned):

- _vegetation_clustering
  - data
    - pond_2.txt
    - pond_3a.txt
  - method
    - __init__.py
    - attribute_space.py
    - dimensional_reduction.py
    - improve_labels_with_graph.py
    - perpare_data.py
  - IHR_evaluation.ipynb
  - IHR_paper_method_only.ipynb
  - IHR_paper_workflow.ipynb
