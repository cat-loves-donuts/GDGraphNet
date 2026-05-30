import pandas as pd
import numpy as np
from scipy.fft import ihfft
from scipy.stats import skew
import os
from pathlib import Path

from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
from random import sample
from numpy.random import uniform
from sklearn.cluster import KMeans

import plotly.express as px
from sklearn.manifold import TSNE

from clustergram import Clustergram
import pickle

# Global constants
cluster_list = tuple(range(1, 13))
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / 'data'
EMBEDDINGS_DIR = REPO_ROOT / 'embedding_paper'


def plot_tsne(data, labels, sample_size, title, file_name):
    # Sample a subset for t-SNE
    sample_indices = np.random.choice(data.shape[0], size=sample_size, replace=False)
    X_sample = data.iloc[sample_indices]
    sample_clusters = labels[sample_indices]
    # X_sample = data
    # sample_clusters = labels
    # The tSNE model
    tsne_model_2d = TSNE(n_components=2, random_state=42)
    tsne_2d_embeddings_values = tsne_model_2d.fit_transform(X_sample)

    x = tsne_2d_embeddings_values[:, 0]
    y = tsne_2d_embeddings_values[:, 1]

    # Assuming tsne_3d_embeddings_values and sample_clusters are already defined
    df = pd.DataFrame({
        'x': tsne_2d_embeddings_values[:, 0],
        'y': tsne_2d_embeddings_values[:, 1],
        'cluster': sample_clusters
    })
    color_sequence = px.colors.qualitative.Set2

    fig = px.scatter(df, x='x', y='y', color='cluster',
                        title=title,
                        color_discrete_sequence=color_sequence)
    fig.update_traces(marker=dict(size=2))  # Adjust the size value as needed

    # Set the plot size
    fig.update_layout(
        width=800,  # Set the width of the plot
        height=800  # Set the height of the plot
    )

    # fig.show()
    fig.write_image(f'./tsne/{file_name}_cgram.png')
  
    

def process_embeddings(file_path: str, cluster_list: list) -> pd.DataFrame:
    
    # Load the data. Assumes the OA column
    print(f"Processing file: {file_path}.")
    data = pd.read_csv(file_path, low_memory=False, thousands=',')
    data.set_index('OA', inplace=True)    
    data.sort_index(inplace=True)
    # print(data.head())
    file_name = file_path.split('/')[-1].split('.')[0]

    #print("Calculating Hopkins statistic.")
    #hopkins = np.mean([hopkins_statistic(data) for _ in tqdm(range(20))])
    #print(f"The Hopkins statistic of clusterability is: {hopkins%.3}")

    data.apply(skew, axis='rows').hist(bins=25)
    plt.savefig(f'./skew/{file_name}_skew.png')
    plt.close() 

    print('t-SNE plot - Should show good data separation.')
    kmeans_tsne_plot(data, "2D t-SNE plot of embeddings with 8 K-Means clusters", file_name= file_name)

    cgram = Clustergram(cluster_list, method='kmeans', backend='sklearn')
    cgram.fit(data)
    cgram.plot()
    # plt.show()
    plt.savefig(f'./cgram/{file_name}_cgram.png')
    plt.close() 
    print('Silhouette Score - Higher is better to max 1.0.')
    cgram.silhouette_score().plot()
    # plt.show()
    plt.savefig(f'./silhouette/{file_name}_silhouette.png')
    plt.close() 
    print('Calinski Harabasz Score - Higher is better')
    cgram.calinski_harabasz_score().plot()
    # plt.show()
    plt.savefig(f'./calinski/{file_name}_calinski.png')
    plt.close() 
    print('Davies Bouldin Score - Lower is better to min 0.0.')
    cgram.davies_bouldin_score().plot()
    # plt.show()
    plt.savefig(f'./davies/{file_name}_davies.png')
    plt.close() 
    return cgram
    
    
def kmeans_tsne_plot(data, title, file_name):
    k = KMeans(n_clusters=8, max_iter=1000, n_init=100, random_state=42)
    k_labels = k.fit_predict(data)
    print(pd.DataFrame(k_labels).value_counts())
    plot_tsne(data, k_labels, 50_000, title, file_name)
    
    

if __name__ == "__main__":

    directory_path = EMBEDDINGS_DIR
    if not directory_path.exists():
        raise FileNotFoundError(f'Expected embeddings directory at {directory_path}')
    all_cgram = []
    for filename in os.listdir(directory_path):        
        file_path = directory_path / filename

        if os.path.isfile(file_path):
            all_cgram.append(process_embeddings(file_path, cluster_list))
	    
    all_labels = []
    for c in all_cgram:
        all_labels.append(c.labels_)


    feature_data = pd.read_csv(DATA_DIR / '2021_census_combined_percent_reordered.csv')
    
    feature_data.set_index('OA', inplace=True)
    feature_data.drop(columns=['Density'], inplace=True)
    feature_data.sort_index(inplace=True)

    for l in all_labels:
        l.set_index(feature_data.index, inplace=True)
        
    labels_save_file = 'all_labels_boxcox_nobatch_new_loss_original_feature.pickle'
    labels_save_data = {
        'name': 'all-labels',
        'labels':all_labels,
        'cgram':all_cgram,
        'feature_data': feature_data,
    }

    with open(labels_save_file, 'wb') as f:
        # Pickle the 'data' dictionary using the highest protocol available.
        pickle.dump(labels_save_data, f, pickle.HIGHEST_PROTOCOL)
        
