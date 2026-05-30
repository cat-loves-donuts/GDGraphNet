import torch
from torch_geometric.nn import GCNConv, GAE, TransformerConv
import pandas as pd
import torch
import ast
from torch_geometric.data import Data
import geopandas as gpd
from process_data import (
    get_feature_data,
    get_feature_data_oa,
    create_graph_connectivity,
)
import torch.nn as nn
from scipy.stats import boxcox
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import wandb
import numpy as np
from torch_geometric.data import Data, DataLoader
from torch_geometric.loader import NeighborLoader


# define the transfomer encoder
class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(TransformerEncoder, self).__init__()

        self.embedding_layer = nn.Linear(input_dim, output_dim)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=output_dim, nhead=5, dim_feedforward=4 * output_dim, dropout=0.1
        )

    def forward(self, x, edge_index):

        output = self.embedding_layer(x)
        output = self.encoder_layer(output)

        return output


# Define the MLP Encoder
class MLPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLPEncoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x, edge_index=None):
        return self.fc(x)


# Define the GCN Encoder
# edge weights
class GCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GCNEncoder, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        x = torch.relu(x)
        x = self.conv3(x, edge_index)
        return x


# Define the GraphTransformer Encoder
#edge_attr
class GraphTransformerEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, heads=2):
        super(GraphTransformerEncoder, self).__init__()
        self.transformer1 = TransformerConv(input_dim, hidden_dim, heads=heads)
        self.transformer2 = TransformerConv(hidden_dim * heads, hidden_dim, heads=1)
        self.transformer3 = TransformerConv(hidden_dim, output_dim, heads=1)

    def forward(self, x, edge_index):
        x = self.transformer1(x, edge_index)
        x = torch.relu(x)
        x = self.transformer2(x, edge_index)
        x = torch.relu(x)
        x = self.transformer3(x, edge_index)
        return x


# Define the MLP Decoder
class MLPDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLPDecoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x, edge_index=None, sigmoid=True):
        x = self.fc(x)
        if sigmoid:
            x = torch.sigmoid(x)
        return x


# Define the GCN Decoder
class GCNDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GCNDecoder, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, output_dim)

    def forward(self, z, edge_index, edge_attr, sigmoid=True):
        edge_attr = edge_attr.view(-1)
        z = self.conv1(z, edge_index, edge_attr)
        z = torch.relu(z)
        z = self.conv2(z, edge_index, edge_attr)
        z = torch.relu(z)
        z = self.conv3(z, edge_index, edge_attr)
        if sigmoid:
            z = torch.sigmoid(z)
        return z


# Define the GraphTransformer Decoder
class GraphTransformerDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, heads=2):
        super(GraphTransformerDecoder, self).__init__()
        self.transformer1 = TransformerConv(input_dim, hidden_dim, heads=heads, edge_dim=1)
        self.transformer2 = TransformerConv(hidden_dim * heads, hidden_dim, heads=1, edge_dim=1)
        self.transformer3 = TransformerConv(hidden_dim, output_dim, heads=1, edge_dim=1)

    def forward(self, z, edge_index, edge_attr, sigmoid=True):
        z = self.transformer1(z, edge_index, edge_attr)
        z = torch.relu(z)
        z = self.transformer2(z, edge_index, edge_attr)
        z = torch.relu(z)
        z = self.transformer3(z, edge_index, edge_attr)
        if sigmoid:
            z = torch.sigmoid(z)
        return z


class CustomGAE(GAE):
    def __init__(self, encoder, decoder=None, correlationMLP=None, decoder_recon=None):
        super(CustomGAE, self).__init__(encoder, decoder)
        self.decoder_recon = decoder_recon
        self.correlationMLP = correlationMLP
    
    def correlation_loss(self, z, edge_index, x):
        if self.correlationMLP == None:
            return None
        src, dst = edge_index
        z_src,z_dst = z[src], z[dst]
        x_src, x_dst = x[src], x[dst]
        edge_features = torch.cat([z_src, z_dst], dim=1)

        latten_correlation = self.correlationMLP(edge_features)
        feature_correlation = F.cosine_similarity(x_src, x_dst)

        # return F.kl_div(torch.log(latten_correlation.squeeze(-1)), feature_correlation, log_target=True)
        return F.mse_loss(latten_correlation.squeeze(-1), feature_correlation)
    
    def latten_corration(self, z, edge_index):
        src, dst = edge_index
        z_src,z_dst = z[src], z[dst]
        edge_features = torch.cat([z_src, z_dst], dim=1)
        latten_correlation = self.correlationMLP(edge_features)

        return latten_correlation
    


class CorrelationMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(CorrelationMLP, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.fc(x)


# Benchmark function
def benchmark(
    encoder, x, edge_index, edge_weights, decoder_type=None, encoder_type=None, batch_flag=True, epochs=200, new_structure=True
):
    # Define and include the decoder
    if decoder_type == "GCNDecoder":
        decoder = GCNDecoder(input_dim=30, hidden_dim=45, output_dim=61)
    elif decoder_type == "GraphTransformerDecoder":
        decoder = GraphTransformerDecoder(
            input_dim=30, hidden_dim=45, output_dim=61
        ).to(device)
    elif decoder_type == "MLPDecoder":
        decoder = MLPDecoder(input_dim=30, hidden_dim=45, output_dim=61)
    else:
        decoder = None  # Default GAE decoder
    
    if new_structure:
        mlp_correlation = CorrelationMLP(30*2, 1)
    else:
        mlp_correlation = None
    model = CustomGAE(encoder, decoder=None, correlationMLP=mlp_correlation, decoder_recon=decoder)
    model.to(device)
    # Optimizer includes both encoder and decoder parameters if a custom decoder is used
    optimizer = torch.optim.Adam(model.parameters())

    # Training loop
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # Encode the graph
        if batch_flag == True:
            graph = Data(x=x, edge_index=edge_index, edge_attr=edge_weights)
            train_loader = NeighborLoader(
                graph,
                num_neighbors=[4, 8],  # Sample 4 and 8 neighbors at 1st and 2nd hop
                batch_size=1024,
                # directed=False,
                subgraph_type="induced",
                # All nodes as input
            )
            loss_record = []
            for batch in train_loader:
                batch = batch.to(device)
                if decoder == None:
                    z = model.encode(batch.x, batch.edge_index)
                    loss = model.correlation_loss(z, batch.edge_index, batch.x) if new_structure else model.recon_loss(z, batch.edge_index)
                    loss_record.append(loss.item())
                    loss.backward()
                    optimizer.step()
                    continue
                z = model.encode(batch.x, batch.edge_index)
                loss = model.correlation_loss(z, batch.edge_index, batch.x) if new_structure else model.recon_loss(z, batch.edge_index)
                batch.edge_attr = model.latten_corration(z, batch.edge_index)
                x_recon = model.decoder_recon(z, batch.edge_index, batch.edge_attr)
                loss += F.mse_loss(x_recon, batch.x)
                loss_record.append(loss.item())
                loss.backward()
                optimizer.step()

            wandb.log({"epoch_loss": float(np.mean(loss_record))}, step=epoch)
            continue
        z = model.encode(x, edge_index)
        loss = model.correlation_loss(z, edge_index, x) if new_structure else model.recon_loss(z, edge_index)
        edge_attr = model.latten_corration(z, edge_index)
        if decoder == None:
            loss.backward()
            optimizer.step()
            wandb.log({"epoch_loss": float(loss)}, step=epoch)
            continue
        x_recon = model.decoder_recon(z, edge_index, edge_attr)
        loss += F.mse_loss(x_recon, x)
        wandb.log({"epoch_loss": float(loss)}, step=epoch)
        loss.backward()
        optimizer.step()

    print("done")
    with torch.no_grad():
        model.eval()
        z = model.encode(x, edge_index)
    return z


def get_adjacency_data(file_path):
    """Get the graph adjacency data"""
    # Load the Excel file
    data = pd.read_csv(file_path)
    data = data.sort_values(by="OA")
    # Convert to lists and create an indexing dict
    data["adjacent"] = data["adjacent"].apply(ast.literal_eval)
    lsoa_to_index = {lsoa: idx for idx, lsoa in enumerate(data["OA"])}
    return data, lsoa_to_index


def get_feature_data(census_file):
    census_df = pd.read_csv(census_file)
    census_df.set_index("geography code", inplace=True)
    eth_pc = census_df["EM_pc"]
    census_df.drop("EM_pc", axis="columns", inplace=True)
    return census_df, eth_pc


def create_graph_connectivity(data, lsoa_to_index):
    """Create the graph connections from the adjacency data"""
    edge_index_from = []
    edge_index_to = []
    # Populate the edge lists. Make sure the LSOA is in the list but is not the current LSOA
    for index, row in data.iterrows():
        node_index = lsoa_to_index[row["OA"]]
        for neighbour in row["adjacent"]:
            if neighbour in lsoa_to_index and neighbour != row["OA"]:
                neighbor_index = lsoa_to_index[neighbour]
                edge_index_from.append(node_index)
                edge_index_to.append(neighbor_index)
    print(edge_index_from[:10], edge_index_to[:10])
    # Convert edge lists and make graph
    edge_index = torch.tensor([edge_index_from, edge_index_to], dtype=torch.long)
    graph_data = Data(edge_index=edge_index)
    return graph_data


def merge_features_with_geo(
    data_file,
    device,
    graph_connectivity_data,
):
    if OA_data:
        features = get_feature_data_oa(data_file, normalise_density=True)
        eth_pc = ""
        oa_labels = pd.read_csv(oa_labels_path)
        oa_labels.set_index("OA", inplace=True)
        x_and_y = pd.merge(features, oa_labels, on="OA", how="outer")
    else:
        features, eth_pc = get_feature_data(data_file)
    feature_data = torch.tensor(x_and_y.iloc[:, :-1].to_numpy(), dtype=torch.float).to(
        device
    )
    labels = torch.tensor(x_and_y.iloc[:, -1].to_numpy(), dtype=torch.int).to(device)
    graph_connectivity_data.x = feature_data  # Node features
    graph_connectivity_data.y = labels
    return eth_pc, features


def generate_connections(features, graph_connectivity_data, lsoa_to_index):
    print(f"Calculating connections.")
    connections = {}
    for lsoa in features.index:
        index = lsoa_to_index[lsoa]
        connected = (
            graph_connectivity_data.edge_index[1][
                graph_connectivity_data.edge_index[0] == index
            ]
            .cpu()
            .numpy()
            .tolist()
        )
        connections[index] = connected


OA_data = True
oa_labels_path = "data/oac21ew_deleted.csv"
device = "cuda" if torch.cuda.is_available() else "cpu"
adj_file = "data/oa_2021_adjacency.csv"
data, lsoa_to_index = get_adjacency_data(adj_file)
graph_connectivity_data = create_graph_connectivity(data, lsoa_to_index).to(device)
data_file = "data/2021_census_combined_percent_reordered.csv"
eth_pc, features = merge_features_with_geo(data_file, device, graph_connectivity_data)
box_cox = True

if box_cox == True:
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


x = graph_connectivity_data.x.to(device)
edge_index = graph_connectivity_data.edge_index.to(device)
edge_weights= torch.ones(edge_index.shape[1], 1)

combinations = [
    # ("GCNEncoder", 'DefaultDecoder'),
    # ("GraphTransformerEncoder", 'DefaultDecoder'),
    # ("MLPEncoder", "MLPDecoder"),
    ("MLPEncoder", "GCNDecoder"),
    ("MLPEncoder", "GraphTransformerDecoder"),
    # ("GCNEncoder", "MLPDecoder"),
    ("GCNEncoder", "GCNDecoder"),
    # ("GCNEncoder", "GraphTransformerDecoder"),
    # ("GraphTransformerEncoder", "MLPDecoder"),
    # ("GraphTransformerEncoder", "GCNDecoder"),
    ("GraphTransformerEncoder", "GraphTransformerDecoder"),
]

# Test all combinations
for encoder_type, decoder_type in combinations:
    print(f"Start {encoder_type} with {decoder_type}")
    if encoder_type == "MLPEncoder":
        encoder = MLPEncoder(input_dim=61, hidden_dim=45, output_dim=30)
    elif encoder_type == "GCNEncoder":
        encoder = GCNEncoder(input_dim=61, hidden_dim=45, output_dim=30)
    elif encoder_type == "GraphTransformerEncoder":
        encoder = GraphTransformerEncoder(input_dim=61, hidden_dim=45, output_dim=30)
    elif encoder_type == "TransformerEncoder":
        encoder = TransformerEncoder(input_dim=61, hidden_dim=45, output_dim=30)

    wandb.init(
        project="prime-lsoa",
        config={
            "encoder_type": encoder_type,
            "decoder_type": decoder_type,
            "epochs": 200,
        },
        reinit=True,  # Allow reinitializing for each combination
    )
    z = benchmark(
        encoder,
        x,
        edge_index,
        edge_weights,
        decoder_type=decoder_type,
        encoder_type=encoder_type,
        batch_flag=False,
        epochs=100,
        new_structure=True
    )
    z = z.cpu().detach().numpy()
    embeddings = pd.DataFrame(z)
    embeddings["OA"] = data["OA"].values
    embeddings.to_csv(
        "embeddings_2021_boxcox_nobatch_edge_weights" + encoder_type + decoder_type + ".csv",
        index=False,
    )

print("all benchmarks done")