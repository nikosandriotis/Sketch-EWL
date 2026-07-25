#!/usr/bin/env python3
"""
Generate uncertain graph dataset from real-world base graphs.

Creates 5 uncertainty classes per base graph:
- near_deterministic: w ~ Uniform[5, 10]
- broad: w ~ Uniform[1, 10]
- lower_probability: w ~ Uniform[1, 4]
- medium_probability: w ~ Uniform[3, 6]
- bimodal: 50% w ~ Uniform[1, 2], 50% w ~ Uniform[8, 10]

Probability transformation: p(u,v) = 1 - exp(-w / 2)
"""

import os
import json
import csv
import random
import math
from pathlib import Path
from collections import defaultdict

# Configuration
RANDOM_SEED = 42
INPUT_ROOT = "./graphs"          # directory with downloaded Network Repository graphs
OUTPUT_ROOT = "./uncertain_graphs_dataset"  # output directory for uncertain graphs

# Uncertainty class definitions
UNCERTAINTY_CLASSES = {
    0: {
        "name": "near_deterministic",
        "description": "w ~ Uniform[5, 10]",
        "sample": lambda: random.uniform(5, 10)
    },
    1: {
        "name": "broad",
        "description": "w ~ Uniform[1, 10]",
        "sample": lambda: random.uniform(1, 10)
    },
    2: {
        "name": "lower_probability",
        "description": "w ~ Uniform[1, 4]",
        "sample": lambda: random.uniform(1, 4)
    },
    3: {
        "name": "medium_probability",
        "description": "w ~ Uniform[3, 6]",
        "sample": lambda: random.uniform(3, 6)
    },
    4: {
        "name": "bimodal",
        "description": "50% w ~ Uniform[1, 2], 50% w ~ Uniform[8, 10]",
        "sample": lambda: random.uniform(1, 2) if random.random() < 0.5 else random.uniform(8, 10)
    }
}

LAMBDA_PARAM = 2
EXPECTED_CLASS_IDS = {0, 1, 2, 3, 4}


def probability_transform(w):
    """Convert weight to probability: p = 1 - exp(-w / lambda)"""
    return 1 - math.exp(-w / LAMBDA_PARAM)


def parse_dimacs_graph(filepath):
    """Parse DIMACS format graph file."""
    edges = []
    n_nodes = 0
    n_edges = 0
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('c'):
                continue
            parts = line.split()
            if parts[0] == 'p':
                # Header line: p edge <nodes> <edges>
                n_nodes = int(parts[2])
                n_edges = int(parts[3])
            elif parts[0] == 'e':
                # Edge line: e <u> <v>
                u = int(parts[1]) - 1  # Convert to 0-indexed
                v = int(parts[2]) - 1
                edges.append((u, v))
    
    return edges, n_nodes, n_edges


def find_all_base_graphs(input_root):
    """Find all base graph files in the input directory."""
    base_graphs = []
    input_path = Path(input_root)
    
    for class_dir in sorted(input_path.iterdir()):  # Sort directories deterministically
        if not class_dir.is_dir():
            continue
        # Sort files within each directory deterministically
        for graph_file in sorted(class_dir.iterdir()):
            if graph_file.is_file():
                base_graphs.append({
                    'filepath': graph_file,
                    'base_name': graph_file.name,
                    'original_class': class_dir.name
                })
    
    # Sort by (original_class, base_name) for deterministic ordering
    return sorted(base_graphs, key=lambda x: (x['original_class'], x['base_name']))


def generate_uncertain_graph(edges, class_id):
    """Generate uncertain graph variant with given uncertainty class."""
    sampler = UNCERTAINTY_CLASSES[class_id]["sample"]
    uncertain_edges = []
    
    for u, v in edges:
        w = sampler()
        p = probability_transform(w)
        uncertain_edges.append((u, v, p))
    
    return uncertain_edges


def save_uncertain_graph(edges, output_path):
    """Save uncertain graph in text format: u v p"""
    with open(output_path, 'w') as f:
        for u, v, p in edges:
            f.write(f"{u} {v} {p:.6f}\n")


def validate_per_base_graph_classes(labels, expected_base_graphs):
    """
    Validate that each base graph has exactly one of each class_id {0,1,2,3,4}.
    Returns (valid_count, invalid_count, details)
    """
    # Group labels by base_graph (group_id)
    base_graph_classes = defaultdict(set)
    base_graph_class_counts = defaultdict(lambda: defaultdict(int))
    
    for label in labels:
        group_id = label['group_id']
        class_id = label['class_id']
        base_graph_classes[group_id].add(class_id)
        base_graph_class_counts[group_id][class_id] += 1
    
    valid_count = 0
    invalid_count = 0
    details = []
    
    for base_name in expected_base_graphs:
        actual_classes = base_graph_classes.get(base_name, set())
        
        if actual_classes == EXPECTED_CLASS_IDS:
            valid_count += 1
        else:
            invalid_count += 1
            missing = EXPECTED_CLASS_IDS - actual_classes
            extra = actual_classes - EXPECTED_CLASS_IDS
            duplicates = []
            for cid in EXPECTED_CLASS_IDS:
                if base_graph_class_counts[base_name][cid] > 1:
                    duplicates.append((cid, base_graph_class_counts[base_name][cid]))
            
            detail = {
                'base_name': base_name,
                'missing': sorted(missing) if missing else None,
                'extra': sorted(extra) if extra else None,
                'duplicates': duplicates if duplicates else None
            }
            details.append(detail)
    
    return valid_count, invalid_count, details


def main():
    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)
    
    print("=" * 70)
    print("Generating Uncertain Graph Dataset")
    print("=" * 70)
    print(f"Input root: {INPUT_ROOT}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Lambda: {LAMBDA_PARAM}")
    print()
    
    # Create output directories
    output_path = Path(OUTPUT_ROOT)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for class_id, class_info in UNCERTAINTY_CLASSES.items():
        class_dir = output_path / class_info["name"]
        class_dir.mkdir(exist_ok=True)
    
    # Find all base graphs
    print("Scanning for base graphs...")
    base_graphs = find_all_base_graphs(INPUT_ROOT)
    print(f"Found {len(base_graphs)} base graphs")
    print(f"Sorting: deterministic by (original_domain, base_name)")
    print()
    
    # Track statistics
    labels = []
    graph_counter = 0
    class_probabilities = defaultdict(list)
    
    # Process each base graph
    for base_graph in base_graphs:
        base_name = base_graph['base_name']
        filepath = base_graph['filepath']
        original_domain = base_graph['original_class']
        
        # Parse base graph
        try:
            edges, n_nodes, n_edges = parse_dimacs_graph(filepath)
        except Exception as e:
            print(f"Warning: Failed to parse {filepath}: {e}")
            continue
        
        if len(edges) == 0:
            print(f"Warning: No edges found in {filepath}, skipping")
            continue
        
        # Generate 5 uncertain variants
        for class_id, class_info in UNCERTAINTY_CLASSES.items():
            graph_counter += 1
            graph_id = f"g{graph_counter:04d}"
            
            # Generate uncertain edges
            uncertain_edges = generate_uncertain_graph(edges, class_id)
            
            # Save file
            class_name = class_info["name"]
            output_file = output_path / class_name / f"{base_name}.txt"
            save_uncertain_graph(uncertain_edges, output_file)
            
            # Record statistics
            probs = [p for _, _, p in uncertain_edges]
            class_probabilities[class_name].extend(probs)
            
            # Add to labels with original_domain
            labels.append({
                'graph_id': graph_id,
                'base_graph': base_name,
                'original_domain': original_domain,
                'class_id': class_id,
                'class_name': class_name,
                'file_path': f"{class_name}/{base_name}.txt",
                'group_id': base_name,
                'n_nodes': n_nodes,
                'n_edges': len(edges)
            })
    
    # Save labels.csv with original_domain column
    labels_file = output_path / "labels.csv"
    with open(labels_file, 'w', newline='') as f:
        fieldnames = ['graph_id', 'base_graph', 'original_domain', 'class_id', 'class_name', 
                      'file_path', 'group_id', 'n_nodes', 'n_edges']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(labels)
    
    # Save metadata.json
    metadata = {
        'random_seed': RANDOM_SEED,
        'lambda_param': LAMBDA_PARAM,
        'probability_formula': 'p(u,v) = 1 - exp(-w / lambda)',
        'n_base_graphs': len(base_graphs),
        'n_uncertainty_classes': len(UNCERTAINTY_CLASSES),
        'n_generated_graphs': len(labels),
        'uncertainty_classes': {
            str(k): {
                'name': v['name'],
                'description': v['description']
            }
            for k, v in UNCERTAINTY_CLASSES.items()
        },
        'input_source': INPUT_ROOT
    }
    
    metadata_file = output_path / "metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Print summary
    print("=" * 70)
    print("GENERATION SUMMARY")
    print("=" * 70)
    print(f"Base graphs found: {len(base_graphs)}")
    print(f"Generated uncertain graphs: {len(labels)}")
    print(f"Expected: {len(base_graphs) * len(UNCERTAINTY_CLASSES)}")
    print()
    
    # Class counts
    print("Class distribution:")
    class_counts = defaultdict(int)
    for label in labels:
        class_counts[label['class_name']] += 1
    for class_name in sorted(class_counts.keys()):
        print(f"  {class_name}: {class_counts[class_name]}")
    print()
    
    # Probability statistics per class
    print("Probability statistics per class:")
    for class_name in sorted(class_probabilities.keys()):
        probs = class_probabilities[class_name]
        print(f"  {class_name}:")
        print(f"    min: {min(probs):.4f}")
        print(f"    mean: {sum(probs)/len(probs):.4f}")
        print(f"    max: {max(probs):.4f}")
    print()
    
    # Strong validation: check each base graph has exactly one of each class
    print("Strong validation (per-base-graph per-class check):")
    expected_base_names = [bg['base_name'] for bg in base_graphs]
    valid_count, invalid_count, details = validate_per_base_graph_classes(labels, expected_base_names)
    total_base = len(expected_base_names)
    print(f"  Base graphs with all 5 classes exactly once: {valid_count} / {total_base}")
    
    if invalid_count > 0:
        print(f"  ⚠ {invalid_count} base graphs failed validation:")
        for detail in details[:5]:  # Show first 5
            issues = []
            if detail['missing']:
                issues.append(f"missing class_ids {detail['missing']}")
            if detail['extra']:
                issues.append(f"extra class_ids {detail['extra']}")
            if detail['duplicates']:
                dup_str = ", ".join([f"{cid}(x{count})" for cid, count in detail['duplicates']])
                issues.append(f"duplicates: {dup_str}")
            print(f"    - {detail['base_name']}: {', '.join(issues)}")
        if len(details) > 5:
            print(f"    ... and {len(details) - 5} more")
    else:
        print(f"  ✓ All base graphs have exactly one variant per class")
    print()
    
    # Additional validation checks
    print("Additional validation checks:")
    
    # Check 1: labels.csv has expected rows
    expected_rows = len(base_graphs) * 5
    print(f"  labels.csv rows: {len(labels)} (expected: {expected_rows})")
    
    # Check 2: All files exist
    all_files_exist = True
    for label in labels:
        file_path = output_path / label['file_path']
        if not file_path.exists():
            all_files_exist = False
            print(f"  MISSING: {label['file_path']}")
    
    if all_files_exist:
        print(f"  All output files exist: ✓")
    
    # Check 3: Group IDs match base graph names
    group_match = all(label['group_id'] == label['base_graph'] for label in labels)
    print(f"  Group IDs match base graphs: {'✓' if group_match else '✗'}")
    
    # Check 4: Original domain included
    has_domain = all('original_domain' in label and label['original_domain'] for label in labels)
    print(f"  Original domain in all labels: {'✓' if has_domain else '✗'}")
    print()
    
    # Confirmation notes
    print("Implementation confirmations:")
    print(f"  ✓ Deterministic sorting by (original_domain, base_name) applied")
    print(f"  ✓ Original domain column included in labels.csv")
    print(f"  ✓ Per-base-graph per-class validation executed")
    print()
    
    print(f"Output saved to: {OUTPUT_ROOT}")
    print(f"  - Graph files: {OUTPUT_ROOT}/<class_name>/<base_graph>.txt")
    print(f"  - labels.csv: {labels_file}")
    print(f"  - metadata.json: {metadata_file}")


if __name__ == '__main__':
    main()
