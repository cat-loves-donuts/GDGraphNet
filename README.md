# GDGraphNet

This repository contains the experiment code for GDGraphNet. The code is used to generate graph-based embeddings from 2021 census features and OA adjacency data, and then evaluate the clustering quality of those embeddings.

## Project Structure

- `data/`: input CSV files.
- `main_experiments/`: model training and embedding generation scripts.
- `notebooks/`: evaluation and post-analysis code.
- `knn_related/`: simple cluster profiling utilities.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` currently includes:

- `python==3.11.9`
- `torch==2.4.1+cu121`
- `torch-geometric==2.5.3`
- `pandas==2.2.2`
- `numpy==1.26.3`
- `scipy==1.14.1`
- `scikit-learn==1.5.1`
- `tqdm==4.66.5`
- `wandb==0.17.9`
- `geopandas==1.0.1`
- `matplotlib==3.9.2`
- `plotly==6.0.0`
- `clustergram==0.8.1`

Run all scripts from the repository root so paths like `data/...` resolve correctly.

## Data

Main files in `data/`:

- `2021_census_combined_percent_reordered.csv`: census feature table.
- `oa_2021_adjacency.csv`: adjacency list used to build the graph.
- `oac21ew_deleted.csv`: labels used in analysis.

We do not release the dataset directly in this repository. Although the census source data is public, we first need to confirm whether the processed dataset can be redistributed directly. If redistribution is permitted, the dataset will be released in a future update.

## Main Experiments

- `main_experiments/benchmark_embedding_generation.py`: runs the main benchmark across different encoder and decoder combinations.
- `main_experiments/benchmark_embedding_generation_learned_edge.py`: tests a version that learns or reweights graph edges during reconstruction.
- `main_experiments/benchmark_embedding_generation_increased_layers.py`: tests deeper model variants.
- `main_experiments/embedding_generation.py`: trains one model and exports embeddings.
- `main_experiments/process_data.py`: shared data loading and graph construction utilities.

## Evaluation And Analysis

- `notebooks/metrics_calculation.py`: calculates clustering metrics for saved embeddings.
- `notebooks/embedding_clustering_new_loss.ipynb`: notebook for interactive clustering analysis.
- `notebooks/post_analysis.ipynb`: collects and reorganizes saved results.
- `knn_related/knn_testing.py`: creates simple cluster-level summaries.

## Acknowledgements

This work was supported by the Engineering and Physical Sciences Research Council (EPSRC), grant `EP/W032333/1`, under the Protecting Minority Ethnic Communities Online (PRIME) project.
