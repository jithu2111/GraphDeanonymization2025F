"""
Graph De-anonymization Implementation
Implements both seed-based and seed-free de-anonymization techniques
"""

import networkx as nx
import numpy as np
from collections import defaultdict
from typing import Dict, Tuple, Set, List
import heapq


def load_graph(filepath: str) -> nx.Graph:
    """Load graph from edgelist file"""
    try:
        G = nx.read_edgelist(filepath, nodetype=int)
        print(f"Loaded graph from {filepath}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G
    except Exception as e:
        print(f"Error loading graph from {filepath}: {e}")
        raise


def load_seed_mapping(filepath: str) -> Dict[int, int]:
    """Load seed node mappings from file"""
    mapping = {}
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                mapping[int(parts[0])] = int(parts[1])
    print(f"Loaded {len(mapping)} seed mappings from {filepath}")
    return mapping


def save_mapping(mapping: Dict[int, int], filepath: str):
    """Save node mapping to file"""
    with open(filepath, 'w') as f:
        for node1, node2 in sorted(mapping.items()):
            f.write(f"{node1} {node2}\n")
    print(f"Saved {len(mapping)} mappings to {filepath}")


def compute_node_features(G: nx.Graph) -> Dict[int, np.ndarray]:
    """
    Compute comprehensive node features for matching
    Returns dict mapping node -> feature vector
    """
    features = {}

    print("Computing node features...")

    # Basic features
    degree = dict(G.degree())

    # Clustering coefficient
    clustering = nx.clustering(G)

    # Compute centrality measures (may be slow for large graphs)
    print("  Computing betweenness centrality...")
    betweenness = nx.betweenness_centrality(G, k=min(100, G.number_of_nodes()))

    print("  Computing closeness centrality...")
    closeness = nx.closeness_centrality(G)

    print("  Computing eigenvector centrality...")
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=100)
    except:
        eigenvector = {node: 0.0 for node in G.nodes()}

    # Compute neighbor degree statistics
    print("  Computing neighbor statistics...")
    neighbor_degree_avg = {}
    neighbor_degree_max = {}
    neighbor_degree_min = {}

    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        if neighbors:
            neighbor_degrees = [degree[n] for n in neighbors]
            neighbor_degree_avg[node] = np.mean(neighbor_degrees)
            neighbor_degree_max[node] = np.max(neighbor_degrees)
            neighbor_degree_min[node] = np.min(neighbor_degrees)
        else:
            neighbor_degree_avg[node] = 0
            neighbor_degree_max[node] = 0
            neighbor_degree_min[node] = 0

    # Combine into feature vectors
    for node in G.nodes():
        features[node] = np.array([
            degree[node],
            clustering[node],
            betweenness[node],
            closeness[node],
            eigenvector[node],
            neighbor_degree_avg[node],
            neighbor_degree_max[node],
            neighbor_degree_min[node]
        ])

    print(f"Computed features for {len(features)} nodes")
    return features


def compute_structural_similarity(G1: nx.Graph, G2: nx.Graph,
                                  node1: int, node2: int,
                                  known_mapping: Dict[int, int]) -> float:
    """
    Compute structural similarity between two nodes based on their neighborhoods
    and consistency with known mappings
    """
    neighbors1 = set(G1.neighbors(node1))
    neighbors2 = set(G2.neighbors(node2))

    # Check degree similarity
    if abs(len(neighbors1) - len(neighbors2)) > 0:
        degree_sim = 1.0 / (1.0 + abs(len(neighbors1) - len(neighbors2)))
    else:
        degree_sim = 1.0

    # Check how many neighbors are consistently mapped
    mapped_neighbors1 = neighbors1 & known_mapping.keys()
    if mapped_neighbors1:
        expected_neighbors2 = {known_mapping[n] for n in mapped_neighbors1}
        consistency = len(expected_neighbors2 & neighbors2) / len(mapped_neighbors1)
    else:
        consistency = 0.5  # neutral when no mapped neighbors

    # Combine metrics
    similarity = 0.3 * degree_sim + 0.7 * consistency

    return similarity


def seed_based_deanonymization(G1: nx.Graph, G2: nx.Graph,
                               seed_mapping: Dict[int, int]) -> Dict[int, int]:
    """
    Seed-based de-anonymization using propagation algorithm

    Algorithm:
    1. Start with seed mappings
    2. Iteratively expand by finding best matches for unmapped nodes
    3. Prioritize nodes that have many mapped neighbors
    4. Use structural similarity scoring
    """
    print("\n=== Seed-based De-anonymization ===")
    print(f"Initial seeds: {len(seed_mapping)}")

    mapping = seed_mapping.copy()
    mapped_g2_nodes = set(mapping.values())

    # Get all nodes
    all_nodes_g1 = set(G1.nodes())
    all_nodes_g2 = set(G2.nodes())

    unmapped_g1 = all_nodes_g1 - set(mapping.keys())
    unmapped_g2 = all_nodes_g2 - mapped_g2_nodes

    iteration = 0

    while unmapped_g1 and unmapped_g2:
        iteration += 1
        print(f"\nIteration {iteration}: {len(unmapped_g1)} unmapped nodes remaining")

        # Priority queue: (priority, node_g1)
        # Priority is number of mapped neighbors (higher is better, so negative)
        candidates = []

        for node1 in unmapped_g1:
            neighbors1 = set(G1.neighbors(node1))
            mapped_neighbors = len(neighbors1 & set(mapping.keys()))

            if mapped_neighbors > 0:
                # Negative because heapq is min-heap
                heapq.heappush(candidates, (-mapped_neighbors, node1))

        if not candidates:
            # No nodes with mapped neighbors, fall back to degree matching
            print("  No nodes with mapped neighbors, using degree-based matching...")
            for node1 in unmapped_g1:
                degree1 = G1.degree(node1)
                heapq.heappush(candidates, (-degree1, node1))

        # Process top candidates
        matched_this_iteration = 0
        processed = 0
        max_process = min(100, len(candidates))  # Process in batches

        while candidates and processed < max_process:
            _, node1 = heapq.heappop(candidates)

            if node1 not in unmapped_g1:
                continue

            processed += 1

            # Find best match in G2
            best_match = None
            best_score = -1

            for node2 in unmapped_g2:
                score = compute_structural_similarity(G1, G2, node1, node2, mapping)

                if score > best_score:
                    best_score = score
                    best_match = node2

            # Only accept matches with reasonable confidence
            if best_match is not None and best_score > 0.3:
                mapping[node1] = best_match
                unmapped_g1.discard(node1)
                unmapped_g2.discard(best_match)
                matched_this_iteration += 1

        print(f"  Matched {matched_this_iteration} nodes this iteration")

        if matched_this_iteration == 0:
            print("  No good matches found, breaking...")
            break

    # Fill remaining nodes with best available matches
    if unmapped_g1 and unmapped_g2:
        print(f"\nFilling remaining {len(unmapped_g1)} nodes with best guesses...")
        unmapped_g1_list = list(unmapped_g1)
        unmapped_g2_list = list(unmapped_g2)

        for i, node1 in enumerate(unmapped_g1_list):
            if i < len(unmapped_g2_list):
                mapping[node1] = unmapped_g2_list[i]

    print(f"\nFinal mapping size: {len(mapping)}")
    return mapping


def seed_free_deanonymization(G1: nx.Graph, G2: nx.Graph) -> Dict[int, int]:
    """
    Seed-free de-anonymization using feature-based matching

    Algorithm:
    1. Compute comprehensive node features for both graphs
    2. Match nodes based on feature similarity
    3. Use Hungarian algorithm or greedy matching
    """
    print("\n=== Seed-free De-anonymization ===")

    # Compute features
    features1 = compute_node_features(G1)
    features2 = compute_node_features(G2)

    # Normalize features
    print("Normalizing features...")
    all_features = np.vstack(list(features1.values()) + list(features2.values()))
    mean = np.mean(all_features, axis=0)
    std = np.std(all_features, axis=0) + 1e-10

    for node in features1:
        features1[node] = (features1[node] - mean) / std

    for node in features2:
        features2[node] = (features2[node] - mean) / std

    # Sort nodes by degree for stability
    nodes1 = sorted(G1.nodes(), key=lambda n: G1.degree(n), reverse=True)
    nodes2 = sorted(G2.nodes(), key=lambda n: G2.degree(n), reverse=True)

    print(f"Matching {len(nodes1)} nodes...")

    mapping = {}
    used_g2 = set()

    # Greedy matching based on feature similarity
    for i, node1 in enumerate(nodes1):
        if i % 1000 == 0:
            print(f"  Processed {i}/{len(nodes1)} nodes...")

        best_match = None
        best_distance = float('inf')

        # Find best matching node in G2
        for node2 in nodes2:
            if node2 in used_g2:
                continue

            # Euclidean distance in feature space
            distance = np.linalg.norm(features1[node1] - features2[node2])

            if distance < best_distance:
                best_distance = distance
                best_match = node2

        if best_match is not None:
            mapping[node1] = best_match
            used_g2.add(best_match)

    print(f"Matched {len(mapping)} nodes")
    return mapping


def evaluate_mapping(true_mapping: Dict[int, int],
                     predicted_mapping: Dict[int, int]) -> Tuple[float, int, int]:
    """
    Evaluate mapping accuracy
    Returns (accuracy, correct_count, total_count)
    """
    correct = 0
    total = len(true_mapping)

    for node1, true_node2 in true_mapping.items():
        if node1 in predicted_mapping:
            if predicted_mapping[node1] == true_node2:
                correct += 1

    accuracy = correct / total if total > 0 else 0
    return accuracy, correct, total


if __name__ == "__main__":
    print("Graph De-anonymization Implementation\n")

    # Example usage - test on validation dataset
    print("Testing on validation dataset...")

    # Load validation data
    G1_val = load_graph("validation_Dataset/validation_G1.edgelist.txt")
    G2_val = load_graph("validation_Dataset/validation_G2.edgelist .txt")
    true_mapping = load_seed_mapping("validation_Dataset/validation_seed_mapping.txt")

    # Create seed set (use first 10% as seeds)
    seed_size = len(true_mapping) // 10
    seed_mapping = dict(list(true_mapping.items())[:seed_size])

    print(f"\nUsing {len(seed_mapping)} seeds for validation test")

    # Test seed-based
    predicted_mapping = seed_based_deanonymization(G1_val, G2_val, seed_mapping)
    accuracy, correct, total = evaluate_mapping(true_mapping, predicted_mapping)
    print(f"\nSeed-based accuracy: {accuracy:.4f} ({correct}/{total})")