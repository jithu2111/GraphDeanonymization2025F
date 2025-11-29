"""
Fast seed-free de-anonymization using only local features (no expensive centrality)
"""

import networkx as nx
import numpy as np
from graph_deanonymization import load_graph, save_mapping


def compute_fast_features(G: nx.Graph) -> dict:
    """Compute fast local node features only"""
    features = {}

    print("Computing fast local features...")

    # Degree and clustering (fast)
    degree = dict(G.degree())
    clustering = nx.clustering(G)

    # Neighbor degree statistics
    print("  Computing neighbor statistics...")
    neighbor_degree_avg = {}
    neighbor_degree_max = {}
    neighbor_degree_min = {}
    neighbor_degree_std = {}

    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        if neighbors:
            neighbor_degrees = [degree[n] for n in neighbors]
            neighbor_degree_avg[node] = np.mean(neighbor_degrees)
            neighbor_degree_max[node] = np.max(neighbor_degrees)
            neighbor_degree_min[node] = np.min(neighbor_degrees)
            neighbor_degree_std[node] = np.std(neighbor_degrees)
        else:
            neighbor_degree_avg[node] = 0
            neighbor_degree_max[node] = 0
            neighbor_degree_min[node] = 0
            neighbor_degree_std[node] = 0

    # Triangle count (fast)
    print("  Computing triangle counts...")
    triangles = nx.triangles(G)

    # Combine into feature vectors
    for node in G.nodes():
        features[node] = np.array([
            degree[node],
            clustering[node],
            neighbor_degree_avg[node],
            neighbor_degree_max[node],
            neighbor_degree_min[node],
            neighbor_degree_std[node],
            triangles[node]
        ])

    print(f"Computed features for {len(features)} nodes")
    return features


def fast_seed_free_deanonymization(G1: nx.Graph, G2: nx.Graph) -> dict:
    """Fast seed-free matching using only local features"""
    print("\n=== Fast Seed-free De-anonymization ===")

    # Compute fast features
    features1 = compute_fast_features(G1)
    features2 = compute_fast_features(G2)

    # Normalize features
    print("\nNormalizing features...")
    all_features = np.vstack(list(features1.values()) + list(features2.values()))
    mean = np.mean(all_features, axis=0)
    std = np.std(all_features, axis=0) + 1e-10

    for node in features1:
        features1[node] = (features1[node] - mean) / std

    for node in features2:
        features2[node] = (features2[node] - mean) / std

    # Sort nodes by degree for stability
    nodes1 = sorted(G1.nodes(), key=lambda n: G1.degree(n), reverse=True)
    nodes2_list = sorted(G2.nodes(), key=lambda n: G2.degree(n), reverse=True)

    print(f"\nMatching {len(nodes1)} nodes...")

    mapping = {}
    used_g2 = set()

    # For efficiency, create feature matrix for G2
    node2_to_idx = {node: i for i, node in enumerate(nodes2_list)}
    features2_matrix = np.array([features2[node] for node in nodes2_list])

    # Greedy matching with batch processing
    for i, node1 in enumerate(nodes1):
        if i % 1000 == 0:
            print(f"  Processed {i}/{len(nodes1)} nodes...")

        feat1 = features1[node1]

        # Compute distances to all unused nodes in G2
        available_mask = np.array([node2_to_idx[n] not in [node2_to_idx[u] for u in used_g2 if u in node2_to_idx]
                                   for n in nodes2_list if n not in used_g2])

        if len(used_g2) == 0:
            # First iteration - all available
            distances = np.linalg.norm(features2_matrix - feat1, axis=1)
            best_idx = np.argmin(distances)
            best_match = nodes2_list[best_idx]
        else:
            # Find best among unused
            best_match = None
            best_distance = float('inf')

            for node2 in nodes2_list:
                if node2 in used_g2:
                    continue

                distance = np.linalg.norm(features2[node2] - feat1)

                if distance < best_distance:
                    best_distance = distance
                    best_match = node2

        if best_match is not None:
            mapping[node1] = best_match
            used_g2.add(best_match)

    print(f"\nMatched {len(mapping)} nodes")
    return mapping


if __name__ == "__main__":
    print("="*60)
    print("FAST SEED-FREE DE-ANONYMIZATION")
    print("="*60)

    # Load graphs
    G1 = load_graph('Seed_free/unseed_G1.edgelist')
    G2 = load_graph('Seed_free/unseed_G2.edgelist')

    # Run fast de-anonymization
    mapping = fast_seed_free_deanonymization(G1, G2)

    # Save results
    output_file = 'Seed_free/seed_free_output.txt'
    save_mapping(mapping, output_file)

    print(f'\n✓ Seed-free de-anonymization complete!')
    print(f'  Output saved to: {output_file}')