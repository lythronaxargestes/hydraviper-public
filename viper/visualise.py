import itertools as it
import numpy as np
import os
import time

class TreeVisualiser:
    def __init__(self):
        pass

    @staticmethod
    def is_leaf(node):
        return (node.left is None) and (node.right is None)

    def visualise(self, tree, save_path):
        print("Saving tree to", save_path)
        queue = [0]
        parent = dict()
        actions = set()
        while len(queue) > 0:
            node_idx = queue.pop(0)
            node = tree.nodes[node_idx]
            actions.add(tuple(np.atleast_1d(node.value)))
            if node.left is not None:
                parent[node.left] = node_idx
                queue.append(node.left)
            if node.right is not None:
                parent[node.right] = node_idx
                queue.append(node.right)
        actions = list(actions)

        dot_output = []
        queue = [0]

        palette = it.cycle(["#fcb71180", "#f3702180", "#cc004c80",
                            "#6460aa80", "#0089d080", "#0db14b80"])
        colors_arr = [np.array(next(palette)) for _ in actions]

        while len(queue) > 0:
            node_idx = queue.pop(0)
            node = tree.nodes[node_idx]

            action_l = f"Action {node.value}"
            action_c = colors_arr[actions.index(tuple(np.atleast_1d(node.value)))]
            threshold = None if self.is_leaf(node) else "%.2f" % node.threshold

            if self.is_leaf(node):
                text = f'{node_idx} [label="{action_l}", shape=box, color="{action_c}", style=filled,fontname="Arial"] ;'
                dot_output.append(text)
            else:
                state = f"State {node.feature}"
                text = f'{node_idx} [label="{state} \n < {threshold}", color="#6460AA", shape=box,fontname="Arial"] ;'
                dot_output.append(text)

            if node_idx in parent:
                if tree.nodes[parent[node_idx]].left == node_idx:
                    link_to_parent = f'{parent[node_idx]} -> {node_idx} [label="True", arrowsize=0.8, color="#8B8C89",fontname="Arial", angle=30];'
                else:
                    link_to_parent = f'{parent[node_idx]} -> {node_idx} [label="False", arrowsize=0.8, color="#8B8C89",fontname="Arial", angle=30];'
                dot_output.append(link_to_parent)

            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)

        output = "digraph Tree {\n" + "\n".join(dot_output) + "\n}"
        save_path = save_path.replace("results", "visualization_results")
        os.makedirs(save_path[:save_path.rfind("/")], exist_ok=True)

        time_str = str(time.time())
        with open(f"{save_path}_{time_str}.tmp", "w") as f:
            f.write(output)

        from subprocess import check_call
        check_call(["dot", "-Tpng", "-Gdpi=800", f"{save_path}_{time_str}.tmp",
                    "-o", f"{save_path}.png"])
        os.remove(f"{save_path}_{time_str}.tmp")

class AbstractTree:
    def __init__(self):
        self.nodes = []

class AbstractNode:
    def __init__(self, feature, threshold, value, left, right, is_leaf=False):
        self.feature = feature
        self.threshold = threshold
        self.value = value
        self.left = None if is_leaf or left == 0 else left
        self.right = None if is_leaf or left == 0 else right

def convert_raw_tree(raw_tree):
    tree = AbstractTree()
    for raw_node in raw_tree:
        if not isinstance(raw_node, np.void):
            break

        node = AbstractNode(feature=raw_node[2], threshold=raw_node[3], value=raw_node[0],
                            left=raw_node[5], right=raw_node[6], is_leaf=raw_node[9])
        tree.nodes.append(node)

    return tree
