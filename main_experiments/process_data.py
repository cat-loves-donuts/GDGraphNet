import pandas as pd
import torch
import ast
from torch_geometric.data import Data
import geopandas as gpd
from sklearn.preprocessing import MinMaxScaler

def remove_scotland(data):
    """Remove Scotland from the data"""
    data = data[~data['OA'].str.startswith('S')]
    return data


def get_adjacency_data(file_path):
    """Get the graph adjacency data"""
    # Load the Excel file
    data = pd.read_csv(file_path)
    # Convert to lists and create an indexing dict
    data['adjacent'] = data['adjacent'].apply(ast.literal_eval)
    lsoa_to_index = {lsoa: idx for idx, lsoa in enumerate(data['OA'])}
    return data, lsoa_to_index


def get_feature_data(census_file):
    census_df = pd.read_csv(census_file)
    census_df.set_index('geography code', inplace=True)
    eth_pc = census_df['EM_pc']
    census_df.drop('EM_pc', axis="columns", inplace=True)
    return census_df, eth_pc


def get_feature_data_oa(census_file, normalise_density=False, index_column='OA'):
    oa_df = pd.read_csv(census_file)
    if normalise_density:
        # oa_df['Density'] = (oa_df['Density'] - oa_df['Density'].min()) / (oa_df['Density'].max() - oa_df['Density'].min())
        scaler = MinMaxScaler()
        oa_df.Density = scaler.fit_transform(oa_df.Density.values.reshape(-1, 1))
    # oa_df.drop("Unnamed: 0", axis="columns", inplace=True)
    oa_df.set_index(index_column, inplace=True)
    oa_df = oa_df.sort_index()
    return oa_df


def create_graph_connectivity(data, lsoa_to_index):
    """Create the graph connections from the adjacency data"""
    edge_index_from = []
    edge_index_to = []
    # Populate the edge lists. Make sure the LSOA is in the list but is not the current LSOA
    for index, row in data.iterrows():
        node_index = lsoa_to_index[row['OA']]
        for neighbour in row['adjacent']:
            if neighbour in lsoa_to_index and neighbour != row['OA']:
                neighbor_index = lsoa_to_index[neighbour]
                edge_index_from.append(node_index)
                edge_index_to.append(neighbor_index)
    print(edge_index_from[:10], edge_index_to[:10])
    # Convert edge lists and make graph
    edge_index = torch.tensor([edge_index_from, edge_index_to], dtype=torch.long)
    graph_data = Data(edge_index=edge_index)
    return graph_data


