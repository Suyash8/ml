import math
from collections import Counter, defaultdict

# 1. Dataset & Metadata
dataset = [
    ["Sunny", "High", "Low", "Good", "No"],
    ["Sunny", "High", "Low", "Poor", "No"],
    ["Cloudy", "High", "Medium", "Good", "Yes"],
    ["Rainy", "Medium", "Medium", "Good", "Yes"],
    ["Rainy", "Low", "High", "Good", "Yes"],
    ["Rainy", "Low", "High", "Poor", "No"],
    ["Cloudy", "Low", "High", "Poor", "Yes"],
    ["Sunny", "Medium", "Low", "Good", "No"],
    ["Sunny", "Low", "High", "Good", "Yes"],
    ["Rainy", "Medium", "Medium", "Poor", "Yes"]
]
features = ["Weather", "Assignment Load", "Free Time", "Internet"]

# 2. Entropy and Splitting Helpers
def entropy(data, prefix=""):
    labels = [row[-1] for row in data]
    total = len(labels)
    ent, formula_parts = 0, []
    
    for label, count in Counter(labels).items():
        pi = count / total
        ent -= pi * math.log2(pi)
        formula_parts.append(f"-({count}/{total})log2({count}/{total})")
        
    print(f"{prefix}H = {' '.join(formula_parts)} = {ent:.4f}")
    return ent

def split_dataset(data, feature_index):
    splits = defaultdict(list)
    for row in data: 
        splits[row[feature_index]].append(row)
    return splits

def information_gain(data, feature_index):
    f_name = features[feature_index]
    print(f"\nEvaluating '{f_name}':")
    
    total_entropy = entropy(data, "  Base ")
    splits = split_dataset(data, feature_index)
    weighted_entropy, total_size = 0, len(data)
    
    for value, subset in splits.items():
        print(f"  Branch '{value}' ({len(subset)}/{total_size}): ", end="")
        weighted_entropy += (len(subset) / total_size) * entropy(subset)
        
    info_gain = total_entropy - weighted_entropy
    print(f"  IG({f_name}) = {total_entropy:.4f} - {weighted_entropy:.4f} = {info_gain:.4f}")
    return info_gain

def majority_class(data):
    return Counter([row[-1] for row in data]).most_common(1)[0][0]

# 3. Decision Tree Generation
class Node:
    def __init__(self, feature=None, value=None, result=None):
        self.feature = feature
        self.value = value
        self.result = result
        self.children = {}

def build_tree(data, available_features, node_name="Root"):
    labels = [row[-1] for row in data]
    
    # Base cases
    if labels.count(labels[0]) == len(labels):
        print(f"Node [{node_name}] -> Leaf: {labels[0]}")
        return Node(result=labels[0])
    if not available_features:
        return Node(result=majority_class(data))

    print(f"\n--- Splitting Node [{node_name}] ---")
    gains = {f: information_gain(data, f) for f in available_features}
    best_feature = max(gains, key=gains.get)
    print(f"--- Best feature for [{node_name}] is {features[best_feature]} ---")

    # Generate current node & evaluate children
    root = Node(feature=features[best_feature])
    splits = split_dataset(data, best_feature)
    remaining = [f for f in available_features if f != best_feature]
    
    for value, subset in splits.items():
        root.children[value] = build_tree(subset, remaining, f"{features[best_feature]}={value}")
    return root

# 4. Tree Layout Printing
def print_tree(node, depth=0):
    indent = "    " * depth
    if node.result is not None:
        print(indent + "->", node.result)
        return
        
    print(indent + f"[Feature: {node.feature}]")
    for value, child in node.children.items():
        print(indent + f"  └── {value}")
        print_tree(child, depth + 1)

# Execution
tree = build_tree(dataset, list(range(len(features))))
print("\nFINAL DECISION TREE")
print_tree(tree)