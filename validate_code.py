"""
Comprehensive validation script for graph de-anonymization project
"""

import networkx as nx
from graph_deanonymization import load_graph, load_seed_mapping

def validate_implementation():
    """Run comprehensive validation checks"""

    print('='*70)
    print('GRAPH DE-ANONYMIZATION CODE VALIDATION')
    print('='*70)

    issues = []
    warnings = []
    info = []

    # ========== SEED-BASED VALIDATION ==========
    print('\n[1/5] Loading seed-based data...')
    try:
        G1_seed = load_graph('Seed_based/seed_G1.edgelist')
        G2_seed = load_graph('Seed_based/seed_G2.edgelist')
        seed_mapping = load_seed_mapping('Seed_based/seed_mapping.txt')
        info.append('✓ Seed-based data loaded successfully')
    except Exception as e:
        issues.append(f'CRITICAL: Failed to load seed-based data: {e}')
        return

    # Check node/edge counts
    if G1_seed.number_of_nodes() == G2_seed.number_of_nodes():
        info.append(f'✓ Seed-based graphs have same node count: {G1_seed.number_of_nodes()}')
    else:
        warnings.append(f'Seed-based graphs have different node counts: G1={G1_seed.number_of_nodes()}, G2={G2_seed.number_of_nodes()}')

    if abs(G1_seed.number_of_edges() - G2_seed.number_of_edges()) <= 10:
        info.append(f'✓ Seed-based graphs have similar edge counts (~{G1_seed.number_of_edges()})')
    else:
        warnings.append(f'Seed-based graphs have different edge counts: G1={G1_seed.number_of_edges()}, G2={G2_seed.number_of_edges()}')

    # ========== SEED-FREE VALIDATION ==========
    print('\n[2/5] Loading seed-free data...')
    try:
        G1_unseed = load_graph('Seed_free/unseed_G1.edgelist')
        G2_unseed = load_graph('Seed_free/unseed_G2.edgelist')
        info.append('✓ Seed-free data loaded successfully')
    except Exception as e:
        issues.append(f'CRITICAL: Failed to load seed-free data: {e}')
        return

    # Check node mismatch
    if G1_unseed.number_of_nodes() != G2_unseed.number_of_nodes():
        node_diff = abs(G1_unseed.number_of_nodes() - G2_unseed.number_of_nodes())
        issues.append(f'CRITICAL: Seed-free graphs have different node counts! G1={G1_unseed.number_of_nodes()}, G2={G2_unseed.number_of_nodes()} (diff={node_diff}). {node_diff} nodes cannot be mapped.')
    else:
        info.append(f'✓ Seed-free graphs have same node count: {G1_unseed.number_of_nodes()}')

    # ========== OUTPUT FILE VALIDATION ==========
    print('\n[3/5] Validating output files...')

    # Validate seed-based output
    try:
        with open('Seed_based/seed_based_output.txt') as f:
            seed_output_lines = f.readlines()

        seed_output = {}
        format_errors = 0
        for i, line in enumerate(seed_output_lines):
            parts = line.strip().split()
            if len(parts) != 2:
                format_errors += 1
            else:
                try:
                    seed_output[int(parts[0])] = int(parts[1])
                except:
                    format_errors += 1

        if format_errors > 0:
            issues.append(f'CRITICAL: {format_errors} format errors in seed_based_output.txt')
        else:
            info.append('✓ Seed-based output format is correct')

        # Check coverage
        if len(seed_output) == G1_seed.number_of_nodes():
            info.append(f'✓ Seed-based output maps all {len(seed_output)} nodes')
        else:
            warnings.append(f'Seed-based output maps {len(seed_output)}/{G1_seed.number_of_nodes()} nodes')

        # Check for duplicate G2 nodes
        g2_nodes_used = list(seed_output.values())
        if len(g2_nodes_used) == len(set(g2_nodes_used)):
            info.append('✓ Seed-based output has no duplicate G2 mappings')
        else:
            duplicates = len(g2_nodes_used) - len(set(g2_nodes_used))
            issues.append(f'CRITICAL: Seed-based output has {duplicates} duplicate G2 node mappings')

    except FileNotFoundError:
        warnings.append('Seed-based output file not found (not generated yet)')
    except Exception as e:
        issues.append(f'Error validating seed-based output: {e}')

    # Validate seed-free output
    try:
        with open('Seed_free/seed_free_output.txt') as f:
            unseed_output_lines = f.readlines()

        unseed_output = {}
        format_errors = 0
        for i, line in enumerate(unseed_output_lines):
            parts = line.strip().split()
            if len(parts) != 2:
                format_errors += 1
            else:
                try:
                    unseed_output[int(parts[0])] = int(parts[1])
                except:
                    format_errors += 1

        if format_errors > 0:
            issues.append(f'CRITICAL: {format_errors} format errors in seed_free_output.txt')
        else:
            info.append('✓ Seed-free output format is correct')

        # Check coverage (should match smaller graph)
        expected_mappings = min(G1_unseed.number_of_nodes(), G2_unseed.number_of_nodes())
        if len(unseed_output) == expected_mappings:
            info.append(f'✓ Seed-free output maps {len(unseed_output)} nodes (max possible)')
        else:
            warnings.append(f'Seed-free output maps {len(unseed_output)}/{expected_mappings} nodes')

        # Check for duplicate G2 nodes
        g2_nodes_used = list(unseed_output.values())
        if len(g2_nodes_used) == len(set(g2_nodes_used)):
            info.append('✓ Seed-free output has no duplicate G2 mappings')
        else:
            duplicates = len(g2_nodes_used) - len(set(g2_nodes_used))
            issues.append(f'CRITICAL: Seed-free output has {duplicates} duplicate G2 node mappings')

    except FileNotFoundError:
        warnings.append('Seed-free output file not found (not generated yet)')
    except Exception as e:
        issues.append(f'Error validating seed-free output: {e}')

    # ========== SEED INTEGRITY CHECK ==========
    print('\n[4/5] Checking seed integrity...')
    try:
        if 'seed_output' in locals():
            seed_mismatches = 0
            for g1_node, g2_node in seed_mapping.items():
                if g1_node in seed_output:
                    if seed_output[g1_node] != g2_node:
                        seed_mismatches += 1

            if seed_mismatches > 0:
                issues.append(f'CRITICAL: {seed_mismatches} seed mappings were changed in output! Seeds must be preserved.')
            else:
                info.append(f'✓ All {len(seed_mapping)} seed mappings preserved in output')
    except:
        pass

    # ========== VALIDATION DATASET TEST ==========
    print('\n[5/5] Testing on validation dataset...')
    try:
        from graph_deanonymization import seed_based_deanonymization, evaluate_mapping

        G1_val = load_graph('validation_Dataset/validation_G1.edgelist.txt')
        G2_val = load_graph('validation_Dataset/validation_G2.edgelist .txt')
        true_mapping = load_seed_mapping('validation_Dataset/validation_seed_mapping.txt')

        # Use 10% seeds
        seed_size = max(1, len(true_mapping) // 10)
        val_seeds = dict(list(true_mapping.items())[:seed_size])

        print(f'  Running with {len(val_seeds)} seeds...')
        predicted = seed_based_deanonymization(G1_val, G2_val, val_seeds)

        accuracy, correct, total = evaluate_mapping(true_mapping, predicted)

        if accuracy >= 0.70:
            info.append(f'✓ Validation accuracy: {accuracy*100:.2f}% ({correct}/{total}) - GOOD')
        elif accuracy >= 0.50:
            warnings.append(f'Validation accuracy: {accuracy*100:.2f}% ({correct}/{total}) - MODERATE')
        else:
            issues.append(f'CRITICAL: Validation accuracy too low: {accuracy*100:.2f}% ({correct}/{total})')

    except Exception as e:
        warnings.append(f'Could not run validation test: {e}')

    # ========== PRINT SUMMARY ==========
    print('\n' + '='*70)
    print('VALIDATION SUMMARY')
    print('='*70)

    if issues:
        print('\n🔴 CRITICAL ISSUES:')
        for i, issue in enumerate(issues, 1):
            print(f'  {i}. {issue}')

    if warnings:
        print('\n⚠️  WARNINGS:')
        for i, warning in enumerate(warnings, 1):
            print(f'  {i}. {warning}')

    if info:
        print('\n✅ PASSED CHECKS:')
        for item in info:
            print(f'  {item}')

    # Overall assessment
    print('\n' + '='*70)
    if len(issues) == 0:
        print('✅ OVERALL: Code validation PASSED')
        print('   Your code appears ready for submission!')
    elif len(issues) <= 2:
        print('⚠️  OVERALL: Code has minor issues')
        print('   Review critical issues above before submission')
    else:
        print('🔴 OVERALL: Code needs fixes')
        print('   Address critical issues before submission')
    print('='*70)


if __name__ == '__main__':
    validate_implementation()