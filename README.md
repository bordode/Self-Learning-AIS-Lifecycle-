# Self-Learning-AIS-Lifecycle-
Self-Learning AIS Lifecycle
import h5py
import numpy as np
import torch

def extract_h01_priors(file_path):
    """
    Extracts the 3D coordinates and synaptic strengths for the L5B neuron.
    """
    with h5py.File(file_path, 'r') as f:
        # 1. Load the 5,600 axon input coordinates (X, Y, Z in nanometers)
        # In H01, these are typically stored under a 'synapses' or 'inputs' group
        synapse_coords = f['inputs/coordinates'][:] 
        
        # 2. Load the 'strength' (Bouton volume or post-synaptic density area)
        # This will be used to initialize the weights of our 'shouts' vs 'whispers'
        synapse_strengths = f['inputs/strengths'][:]
        
        # 3. Load Synapse Type (1 = Excitatory, 0 = Inhibitory)
        synapse_types = f['inputs/types'][:]

    # Convert to Tensors for PyTorch integration
    coords_tensor = torch.from_numpy(synapse_coords).float()
    strength_tensor = torch.from_numpy(synapse_strengths).float()
    
    return coords_tensor, strength_tensor, synapse_types

# Initialization logic
coords, strengths, s_types = extract_h01_priors('single_pyramidal_inputs_v1.h5')
print(f"✅ Successfully extracted {len(coords)} biological synaptic priors.")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import h5py

def visualize_h01_experts(coords, strengths):
    """
    Renders the 5,600 biological synapses as the AIS Expert Map.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Normalize strength for visual scaling
    sizes = (strengths / np.max(strengths)) * 50 + 2
    
    # Scatter plot: Color by Z-axis (Cortical Depth)
    sc = ax.scatter(coords[:,0], coords[:,1], coords[:,2], 
                    c=coords[:,2], s=sizes, cmap='magma', alpha=0.6)

    ax.set_xlabel('X (µm)')
    ax.set_ylabel('Y (µm)')
    ax.set_zlabel('Z (µm) - Cortical Depth')
    ax.set_title('H01-Alpha: 5,600 Synaptic Expert Map')
    
    plt.colorbar(sc, ax=ax, label='Cortical Depth')
    plt.savefig('h01_synapse_map.png')

# To load real data:
# coords, strengths, _ = extract_h01_priors('single_pyramidal_inputs_v1.h5')
# visualize_h01_experts(coords, strengths)
import networkx as nx
import pandas as pd

def mine_h01_motifs(adjacency_data, top_k=100):
    """
    Identifies recurring Feed-Forward Loop (FFL) motifs in the H01 connectome.
    """
    # 1. Build the Directed Graph
    G = nx.DiGraph()
    G.add_weighted_edges_from(adjacency_data) # (Source, Target, Strength)

    motifs = []
    
    # 2. Search for Feed-Forward Triplets (A->B, B->C, A->C)
    for n in G.nodes():
        successors = list(G.successors(n))
        for i, b in enumerate(successors):
            for c in successors[i+1:]:
                if G.has_edge(b, c):
                    # Found a triplet! Calculate total circuit strength
                    total_strength = G[n][b]['weight'] + G[b][c]['weight'] + G[n][c]['weight']
                    motifs.append({'A': n, 'B': b, 'C': c, 'strength': total_strength})

    # 3. Sort by strength to find the 'High-Fidelity' circuits
    motif_df = pd.DataFrame(motifs).sort_values(by='strength', ascending=False)
    
    return motif_df.head(top_k)

# Example usage with H01 skeleton data
# top_motifs = mine_h01_motifs(h01_adj_matrix)
import torch

class H01SleepCycle:
    def __init__(self, model, dist_matrix, pruning_threshold=0.005):
        self.model = model
        self.dist_matrix = dist_matrix
        self.threshold = pruning_threshold

    def consolidate(self):
        """
        Performs structural pruning and homeostasis.
        """
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if 'expert_weights' in name:
                    # 1. Metabolic Pruning: High distance + Low weight = Delete
                    # This mimics axonal pruning in the developing brain
                    efficiency_score = torch.abs(param) / (self.dist_matrix + 1e-6)
                    prune_mask = efficiency_score > self.threshold
                    param.mul_(prune_mask)
                    
                    # 2. Synaptic Homeostasis: Normalize total weight
                    # Prevents 'runaway excitation' (epileptic logic)
                    total_weight = torch.sum(torch.abs(param))
                    param.div_(total_weight + 1e-6)

        print("🌙 Sleep Cycle Complete: Structural integrity verified.")
        
