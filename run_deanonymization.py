"""
Main script to run de-anonymization on both seed-based and seed-free datasets
"""

from graph_deanonymization import (
    load_graph,
    load_seed_mapping,
    save_mapping,
    seed_based_deanonymization,
    seed_free_deanonymization
)


def run_seed_based():
    """Run seed-based de-anonymization"""
    print("\n" + "="*60)
    print("SEED-BASED DE-ANONYMIZATION")
    print("="*60)

    # Load graphs and seed mappings
    G1 = load_graph("Seed_based/seed_G1.edgelist")
    G2 = load_graph("Seed_based/seed_G2.edgelist")
    seed_mapping = load_seed_mapping("Seed_based/seed_mapping.txt")

    # Run de-anonymization
    complete_mapping = seed_based_deanonymization(G1, G2, seed_mapping)

    # Save results
    output_file = "Seed_based/seed_based_output.txt"
    save_mapping(complete_mapping, output_file)

    print(f"\n✓ Seed-based de-anonymization complete!")
    print(f"  Output saved to: {output_file}")

    return complete_mapping


def run_seed_free():
    """Run seed-free de-anonymization"""
    print("\n" + "="*60)
    print("SEED-FREE DE-ANONYMIZATION")
    print("="*60)

    # Load graphs
    G1 = load_graph("Seed_free/unseed_G1.edgelist")
    G2 = load_graph("Seed_free/unseed_G2.edgelist")

    # Run de-anonymization
    mapping = seed_free_deanonymization(G1, G2)

    # Save results
    output_file = "Seed_free/seed_free_output.txt"
    save_mapping(mapping, output_file)

    print(f"\n✓ Seed-free de-anonymization complete!")
    print(f"  Output saved to: {output_file}")

    return mapping


if __name__ == "__main__":
    print("\n" + "="*60)
    print("GRAPH DE-ANONYMIZATION PROJECT")
    print("="*60)

    # Run seed-based de-anonymization
    try:
        seed_based_mapping = run_seed_based()
    except Exception as e:
        print(f"\n✗ Error in seed-based de-anonymization: {e}")
        import traceback
        traceback.print_exc()

    # Run seed-free de-anonymization
    try:
        seed_free_mapping = run_seed_free()
    except Exception as e:
        print(f"\n✗ Error in seed-free de-anonymization: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "="*60)
    print("ALL TASKS COMPLETED")
    print("="*60)