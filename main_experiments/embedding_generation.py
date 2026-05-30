import os
from pathlib import Path
import torch
import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv, GAE, TransformerConv
from torch_geometric.utils import train_test_split_edges
import pandas as pd
import torch
import ast
from torch_geometric.data import Data
import geopandas as gpd
from process_data import get_feature_data, get_feature_data_oa, create_graph_connectivity
import numpy as np
import wandb
import torch.nn as nn
from scipy.stats import yeojohnson, boxcox
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / 'data'

# MLP Encoder
class MLPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLPEncoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x, edge_index=None):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# GNN Decoder
class GNNDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GNNDecoder, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, output_dim)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x, edge_index, sigmoid=False):
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        x = self.dropout(x)
        x = self.conv3(x, edge_index)
        if sigmoid:
            x = torch.sigmoid(x)
        return x

# GAE Model with MLP Encoder and GNN Decoder
class MLPGNNGAE(GAE):
    def __init__(self, mlp_input_dim, mlp_hidden_dim, mlp_output_dim, 
                 gnn_hidden_dim, gnn_output_dim):
        encoder = MLPEncoder(mlp_input_dim, mlp_hidden_dim, mlp_output_dim)
        super(MLPGNNGAE, self).__init__(encoder)
        self.decoder_1 = GNNDecoder(mlp_output_dim, gnn_hidden_dim, gnn_output_dim)

    def decode_1(self, z, edge_index):
        # Decode the latent embeddings using the GNN decoder
        return self.decoder(z, edge_index)

class GCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCNEncoder, self).__init__()
        
        self.conv1 = TransformerConv(in_channels, 2 * out_channels) # cached only for transductive learning
        self.conv2 = TransformerConv(2 * out_channels, out_channels) # cached only for transductive learning

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv2(x, edge_index)

def train():
    model.train()
    optimizer.zero_grad()
    z = model.encode(x, edge_index)
    x_recon = model.decode_1(z, edge_index)
    loss = model.recon_loss(x_recon, edge_index)
    #if args.variational:
    #   loss = loss + (1 / data.num_nodes) * model.kl_loss()
    loss.backward()
    optimizer.step()
    return float(loss)


def get_adjacency_data(file_path):
    """Get the graph adjacency data"""
    # Load the Excel file
    data = pd.read_csv(file_path)
    data = data.sort_values(by='OA')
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

def merge_features_with_geo(data_file, device, graph_connectivity_data, s):
    if s["OA_data"]:
        features = get_feature_data_oa(data_file, normalise_density=s['normalise_density'])
        eth_pc = ""
        oa_labels = pd.read_csv("./data/" + s["oa_labels"])
        # oa_labels.drop("Unnamed: 0", axis="columns", inplace=True)
        oa_labels.set_index('OA', inplace=True)
        x_and_y = pd.merge(features, oa_labels, on='OA', how='outer')
    else:
        features, eth_pc = get_feature_data(data_file)
    feature_data = torch.tensor(x_and_y.iloc[:, :-1].to_numpy(), dtype=torch.float).to(device)
    labels = torch.tensor(x_and_y.iloc[:, -1].to_numpy(), dtype=torch.int).to(device)
    graph_connectivity_data.x = feature_data  # Node features
    graph_connectivity_data.y = labels
    return eth_pc, features

def generate_connections(features, graph_connectivity_data, lsoa_to_index):
    print(f"Calculating connections.")
    connections = {}
    for lsoa in features.index:
        index = lsoa_to_index[lsoa]
        connected = graph_connectivity_data.edge_index[1][
            graph_connectivity_data.edge_index[0] == index].cpu().numpy().tolist()
        connections[index] = connected

s = {
    "device": "cuda",
    # "data_file": "./data/2021_census_features_same.csv",
    "data_file": "2021_census_combined_percent_reordered.csv",
    "model_types": [GCNConv],
    # "model_types": [GATv2Conv, SAGEConv, TransformerConv, GCNConv],
    "lr": 0.001,
    "embed_size": 61,
    "n_epochs": 100,
    "optimiser": torch.optim.Adam,
    "n_classes": 0,
    "region_only": None,
    "train_gae": True,
    "gae_reconstructs_nodes": False,     # GAE reconstructs node or graph
    "model_file": './models/model_for_sim.pth',
    "adj_file": 'oa_2021_adjacency.csv',
    "OA_data": True,
    "oa_labels": 'oac21ew_deleted.csv',
    "batch_size": 4096,
    "normalise_density": True,
}


device = 'cuda' if torch.cuda.is_available() else "cpu"
print(device)
adj_file = DATA_DIR / 'oa_2021_adjacency.csv'
data, lsoa_to_index = get_adjacency_data(adj_file)

graph_connectivity_data = create_graph_connectivity(data, lsoa_to_index).to(device)
data_file = DATA_DIR / '2021_census_combined_percent_reordered.csv'
eth_pc, features = merge_features_with_geo(data_file, device, graph_connectivity_data, s)
# feature_data_ihs = np.arcsinh(features)

index = features.index
eta = features.min().min() - 0.0001
box_cox_data = {}
for col in tqdm(features.columns):    
    feature_data_bc, _ = boxcox(features[col].to_numpy() - eta)
    box_cox_data[col] = feature_data_bc
box_cox_df = pd.DataFrame(box_cox_data)
# Shift the data back to the original range.
box_cox_df += eta
features = box_cox_df
features.index = index
generate_connections(features, graph_connectivity_data, lsoa_to_index)

out_channels = 30
num_features = 61
epochs = 200

# model
# model = GAE(GCNEncoder(num_features, out_channels))
model = MLPGNNGAE(
        mlp_input_dim=num_features,
        mlp_hidden_dim=45,
        mlp_output_dim=30,
        gnn_hidden_dim=45,
        gnn_output_dim=num_features  # Reconstruct original features
    )


# move to GPU (if available)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
x = graph_connectivity_data.x.to(device)
edge_index = graph_connectivity_data.edge_index.to(device)

# inizialize the optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

run_config = ''
wandb.init(
    project="prime-lsoa",
    config=run_config
)
for epoch in range(1, epochs + 1):
    loss = train()
    print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
    wandb.log({'epoch_loss': loss}, step=epoch)


model.eval()
z = model.encode(x, edge_index)
z = z.cpu().detach().numpy()
embeddings = pd.DataFrame(z)
embeddings['OA'] = data['OA'].values
embeddings.to_csv("embeddings_2021_mlpgnn_epoch200_boxcox.csv", index=False)