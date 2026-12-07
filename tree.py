import pickle

import numpy as np

from purity import *
from node import *


# one child of a split: the condition that selects it and the rows that satisfy it
class Partition:
    def __init__(self, condition: Condition, subset):
        self._condition = condition
        self._subset = subset


# an object that contains all the information about the split decision
class SplitStruct:
    def __init__(self, info_gain: float = 0, feature_index: int = 0, condition: str = "==",
                 split_values: any = None, type=None):
        self._info_gain = info_gain          # entropy reduction achieved by this split
        self._feature_index = feature_index  # column position the split is made on
        self._condition = condition          # "==" (bool / categorical); numeric builds "<=" / ">" itself
        self._split_values = split_values    # threshold ([t]) or the list of values compared against
        self._partitions = []                # filled in once the best split is chosen
        self._type = type                    # "numeric", "bool" or "categorical"


class Tree:
    def __init__(self, name, S, A, max_depth=None):
        self._root = None
        # tree name, used for saving and loading later
        self._name = name
        # S (data set) and A (list of attribute column indexes, label column excluded)
        self._S = S
        self._A = A
        # max_depth limits the depth of the tree, None means unlimited
        self._max_depth = max_depth
        # feature names, only used to print the tree
        self._x = S.columns.values.tolist()

    # finds the split with the highest information gain over all given features
    # returns None when no feature gives a useful split
    @staticmethod
    def findBestSplitEntropy(S, A) -> (SplitStruct | None):
        best_split = SplitStruct()
        # sentinel: any real gain will beat this
        best_split._info_gain = -9999

        L = getLabels(S)
        # entropy of the parent set (before splitting)
        en_s = Entropy(S)

        for att_index in A:
            feature_index = att_index

            att_values = S.iloc[:, att_index].to_numpy()
            att_type = att_values.dtype

            # ---------- numeric feature: try thresholds between sorted values ----------
            if np.issubdtype(att_type, np.number):
                # sort samples (and their labels) by feature value
                sorted_indeces = np.argsort(att_values)
                sorted_labels = L[sorted_indeces]
                sorted_values = att_values[sorted_indeces]

                # start with every sample on the "right" and none on the "left"
                classes, right_counts = np.unique(L, return_counts=True)
                left_counts = np.zeros_like(right_counts)

                # map each class label to its position in the counts arrays
                class_to_index = {c: i for i, c in enumerate(classes)}

                # sweep through the sorted values, moving one sample at a time
                # from right to left (so counts update incrementally, no re-counting)
                for i in range(len(sorted_values) - 1):

                    class_index = class_to_index[sorted_labels[i]]

                    left_counts[class_index] += 1
                    right_counts[class_index] -= 1

                    # can't put a threshold between two equal values
                    if sorted_values[i] == sorted_values[i + 1]:
                        continue

                    # candidate threshold: samples with value <= this go left
                    threshold = (sorted_values[i] + sorted_values[i + 1]) / 2.0

                    # sizes of each side and their weights
                    sum1 = np.sum(right_counts)
                    sum2 = np.sum(left_counts)
                    total = sum1 + sum2

                    w1 = sum1 / total
                    w2 = sum2 / total

                    # gain = parent entropy - weighted entropy of the two children
                    info_gain = en_s - (w1 * EntropyFromCounts(right_counts)
                                        + w2 * EntropyFromCounts(left_counts))

                    # keep the best split found so far
                    if info_gain > best_split._info_gain:
                        best_split._info_gain = info_gain
                        best_split._type = "numeric"
                        best_split._feature_index = feature_index
                        best_split._split_values = [threshold]

            # ---------- boolean feature: only one possible split (True vs False) ----------
            elif np.issubdtype(att_type, np.bool_):
                # sorting puts all False samples first, then all True
                sorted_indeces = np.argsort(att_values)
                sorted_labels = L[sorted_indeces]
                sorted_values = att_values[sorted_indeces]

                n_false = np.sum(~sorted_values)

                # feature is constant -> useless split, skip it
                if n_false == 0 or n_false == len(sorted_values):
                    continue

                # label counts for the False group and the True group
                _, false_counts = np.unique(sorted_labels[:n_false], return_counts=True)
                _, true_counts = np.unique(sorted_labels[n_false:], return_counts=True)

                sum1 = np.sum(true_counts)
                sum2 = np.sum(false_counts)
                total = sum1 + sum2

                w1 = sum1 / total
                w2 = sum2 / total

                # same information gain formula as above
                info_gain = en_s - (w1 * EntropyFromCounts(true_counts)
                                    + w2 * EntropyFromCounts(false_counts))

                if info_gain > best_split._info_gain:
                    best_split._info_gain = info_gain
                    best_split._type = "bool"
                    best_split._condition = "=="
                    best_split._feature_index = feature_index
                    best_split._split_values = [True, False]

            # ---------- categorical feature: one branch per distinct value ----------
            elif att_type == object or np.issubdtype(att_type, np.str_):
                # counts[value][label] = number of samples with that value and label
                counts = {}
                for value, label in zip(att_values, L):
                    if value not in counts:
                        counts[value] = {}
                    if label not in counts[value]:
                        counts[value][label] = 0
                    counts[value][label] += 1

                # feature is constant in this subset -> useless split, skip it
                # (without this the same split would repeat forever)
                if len(counts) < 2:
                    continue

                # gain = parent entropy - weighted entropy of every value's group
                len_s = len(L)
                info_gain = en_s
                for label_counts in counts.values():
                    len_subset = sum(label_counts.values())
                    weight = len_subset / len_s
                    info_gain -= weight * EntropyFromCounts(np.array(list(label_counts.values())))

                if info_gain > best_split._info_gain:
                    best_split._info_gain = info_gain
                    best_split._type = "categorical"
                    best_split._condition = "=="
                    best_split._feature_index = feature_index
                    best_split._split_values = list(counts.keys())

        # no feature produced a valid split, or the best one doesn't reduce entropy
        if best_split._info_gain <= 1e-12:
            return None

        # apply the winning split to the data to get the child subsets
        v1 = S.iloc[:, best_split._feature_index]
        if best_split._type != "numeric":
            # bool / categorical: one partition per value
            for value in best_split._split_values:
                condition = Condition(best_split._condition, value)
                mask = Node.handleCondition(v1, value, best_split._condition)
                best_split._partitions.append(Partition(condition, S[mask]))
        else:
            # numeric: two partitions, "<= threshold" and "> threshold"
            threshold = best_split._split_values[0]

            condition1 = Condition("<=", threshold)
            condition2 = Condition(">", threshold)

            mask = Node.handleCondition(v1, threshold, "<=")

            best_split._partitions.append(Partition(condition1, S[mask]))
            best_split._partitions.append(Partition(condition2, S[~mask]))

        return best_split

    # returns the best fitting split (SplitStruct) or None if there isn't one
    # param: S -> the set | A -> the list of attribute indexes | method -> info_gain/Gini
    @staticmethod
    def findBestSplit(S, A, method: str = "info_gain") -> (SplitStruct | None):
        # dispatch on the impurity method (only entropy is implemented so far)
        if method == "info_gain":
            return Tree.findBestSplitEntropy(S, A)
        raise NotImplementedError(f"split method '{method}' is not implemented")

    # builds the tree from the data set and returns the root
    def train(self):
        self._root = self._build(self._S, depth=0)
        return self._root

    # recursively builds the (sub)tree for the subset S
    def _build(self, S, depth):
        L = getLabels(S)
        unique_L, counts = np.unique(L, return_counts=True)

        # stopping case: empty subset -> leaf with no prediction
        if len(unique_L) == 0:
            return Node.createLeafNode(None)

        # most common label, used by every leaf below and as a fallback for predict
        majority = unique_L[np.argmax(counts)]

        # stopping case: too few samples -> leaf with the majority label
        if len(S) <= 5:
            return Node.createLeafNode(majority)

        # stopping case: all samples share one label (pure) -> leaf
        if len(unique_L) == 1:
            return Node.createLeafNode(unique_L[0])

        # stopping case: reached max depth -> leaf with the majority label
        if self._max_depth is not None and depth >= self._max_depth:
            return Node.createLeafNode(majority)

        # otherwise find the best way to split this subset
        split_struct = Tree.findBestSplit(S, self._A)

        # no useful split available -> majority-label leaf
        if split_struct is None:
            return Node.createLeafNode(majority)

        # recurse on every partition, keeping the condition that leads to it
        branches = []
        for partition in split_struct._partitions:
            child = self._build(partition._subset, depth + 1)
            branches.append(Branch(partition._condition, child))

        # decision node: tests one feature, one branch per partition
        return Node.createDecisionNode(split_struct._feature_index, branches, majority)

    # load a previously saved tree from "<name>.pkl"
    @staticmethod
    def load(name: str):
        with open(name + ".pkl", "rb") as file:
            return pickle.load(file)

    # save a tree to "<tree name>.pkl"
    @staticmethod
    def dump(tree: Tree):
        tree._S = None
        with open(tree._name + ".pkl", "wb") as file:
            pickle.dump(tree, file)

    # predict the label of one sample (a list of feature values) by walking the tree
    def predict(self, sample: list):
        return self._root.predict(sample)

    # prints the tree structure
    def __str__(self):
        return "\n".join(self._format(self._root, is_root=True))

    # builds the printed lines of the subtree under `node`
    # prefix -> indentation inherited from the parents
    # is_last -> whether this node is the last child (picks the connector)
    # label -> the condition on the edge leading to this node, e.g. "[<= 30.5] "
    def _format(self, node, prefix="", is_last=True, label="", is_root=False):
        connector = "" if is_root else ("└── " if is_last else "├── ")

        if node.isLeafNode():
            text = f"{label}prediction = {node._prediction}"
        else:
            text = f"{label}{self._x[node._feature_index]}"

        lines = [prefix + connector + text]

        if node.isDecisionNode():
            # the children start right under the feature name:
            # 1) keep the parent's vertical line in the connector column ("│" if more
            #    siblings follow below, blank if this node is the last child)
            # 2) pad with spaces over the rest of the connector and the condition label
            if is_root:
                child_prefix = ""
            else:
                bar = " " if is_last else "│"
                child_prefix = prefix + bar + " " * (len(connector) - 1 + len(label))

            last_index = len(node._branches) - 1
            for k, branch in enumerate(node._branches):
                cond = branch._condition
                edge = f"[{cond._operator} {cond._value}] "
                lines += self._format(branch._child, child_prefix, k == last_index, edge)
        return lines