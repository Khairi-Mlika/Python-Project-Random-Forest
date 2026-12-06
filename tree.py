from functools import total_ordering
from profiling.tracing import label

from numpy.matlib import empty

from purity import *

from node import *

import pickle
from copy import copy

# an object that contains all the information about the split decision
class SplitStruct:
    def __init__(self, info_gain : float = 0 , feature_index : int = 0 , condidition : str = "==" , split_value : any = 0 , s1 = None , s2 = None):
        self._info_gain = info_gain          # entropy reduction achieved by this split
        self._feature_index = feature_index  # column position the split is made on
        self._condidition = condidition      # "<=" (numeric) or "==" (boolean)
        self._split_value = split_value      # threshold / value compared against
        self._s1 = s1                        # subset where the condition is True
        self._s2 = s2                        # subset where the condition is False

class Tree:
    def __init__(self, name, S,A, max_depth=None):
        self._name = name
        self._x = S.columns.values.tolist() #added this attribute just print the name of the feature
        print(f"[TRAIN] '{name}': {len(S)} samples, {len(A)} features, max_depth={max_depth}")
        # building the tree happens immediately at construction
        self._root = self.train(S, A, max_depth)
        print(f"[TRAIN] '{name}': done")


    # finds the split with the highest information gain over all given features
    @staticmethod
    def findBestSplitEntropy(S, A) -> (SplitStruct|None):
        best_split = SplitStruct()
        # sentinel: any real gain will beat this
        best_split._info_gain = -9999

        L = getLabels(S)
        # entropy of the parent set (before splitting)
        en_s = Entropy(S)

        for att_index in A:
            feature_index = att_index

            att_values = S.iloc[:,att_index].to_numpy()
            att_type = att_values.dtype

            # ---------- numeric feature: try thresholds between sorted values ----------
            if np.issubdtype(att_type, np.number):
                # sort samples (and their labels) by feature value
                sorted_indeces = np.argsort(att_values)
                sorted_labels = L[sorted_indeces]
                sorted_values = att_values[sorted_indeces]

                condition = "<="

                # start with every sample on the "right" and none on the "left"
                classes,right_counts = np.unique(L, return_counts=True)
                left_counts = np.zeros_like(right_counts)

                # map each class label to its position in the counts arrays
                class_to_index = {label:i for i,label in enumerate(classes)}

                # sweep through the sorted values, moving one sample at a time
                # from right to left (so counts update incrementally, no re-counting)
                for i in range(len(sorted_values) -1):

                    class_index = class_to_index[sorted_labels[i]]

                    left_counts[class_index] += 1
                    right_counts[class_index] -= 1

                    # can't put a threshold between two equal values
                    if sorted_values[i] == sorted_values[i+1]:
                        continue

                    # candidate threshold: samples with value <= this go left
                    value = sorted_values[i]

                    # sizes of each side and their weights
                    sum1 = np.sum(right_counts)
                    sum2 = np.sum(left_counts)
                    total = sum1 + sum2

                    w1 = sum1 / total
                    w2 = sum2 / total

                    # gain = parent entropy - weighted entropy of the two children
                    info_gain = en_s - (w1 * EntropyFromCounts(right_counts) + w2 * EntropyFromCounts(left_counts))

                    # keep the best split found so far
                    if info_gain > best_split._info_gain:
                        best_split._info_gain = info_gain
                        best_split._condidition = condition
                        best_split._feature_index = feature_index
                        best_split._split_value = value

            # ---------- boolean feature: only one possible split (True vs False) ----------
            elif np.issubdtype(att_type, np.bool):
                # sorting puts all False samples first, then all True
                sorted_indeces = np.argsort(att_values)
                sorted_labels = L[sorted_indeces]
                sorted_values = att_values[sorted_indeces]

                condition = "=="

                n_false = np.sum(~sorted_values)

                # feature is constant -> useless split, skip it
                if n_false == 0 or n_false == len(sorted_values):
                    continue

                # label counts for the False group and the True group
                _,false_counts = np.unique(sorted_labels[:n_false], return_counts=True)
                _,true_counts = np.unique(sorted_labels[n_false:], return_counts=True)

                sum1 = np.sum(true_counts)
                sum2 = np.sum(false_counts)
                total = sum1 + sum2

                w1 = sum1 / total
                w2 = sum2 / total

                # same information gain formula as above
                info_gain = en_s - (w1 * EntropyFromCounts(true_counts) + w2 * EntropyFromCounts(false_counts))

                if info_gain > best_split._info_gain:
                    best_split._info_gain = info_gain
                    best_split._condidition = condition
                    best_split._feature_index = feature_index
                    best_split._split_value = True

        # no feature produced a valid split
        if best_split._info_gain == -9999:
            return None

        # apply the winning split to the data to get the two child subsets
        v1 = S.iloc[:, best_split._feature_index]
        mask = Node.handleCondition(v1 , best_split._split_value , best_split._condidition)

        best_split._s1 = S[mask]    # condition true
        best_split._s2 = S[~mask]   # condition false

        return best_split

    # a function that returns the best fitting split condition (split_struct)
    # param: S -> the set | A -> the list of attribute indexes | method -> info_gain/Gini
    @staticmethod
    def findBestSplit(S, A, method: str = "info_gain") -> SplitStruct:
        # dispatch on the impurity method (only entropy is implemented so far)
        if method == "info_gain":
            return Tree.findBestSplitEntropy(S, A)
        return SplitStruct()

    # recursively builds the tree; returns the root Node of the (sub)tree
    def train(self , S, A, max_depth: int | None = None, depth: int = 0):
        pad = "  " * depth
        L = getLabels(S)
        # unique labels in this subset and how often each appears
        unique_L, counts = np.unique(L, return_counts=True)

        # stopping case: empty subset -> leaf with no prediction
        if(len(unique_L) == 0):
            #print(f"{pad}[LEAF] Error | n={len(S)}")
            return Node.createLeafNode(None)

        # stopping case: too few samples -> leaf with the majority label
        if len(S) <= 5:
            #print(f"{pad}[LEAF] small | n={len(S)} | label={unique_L[np.argmax(counts)]}")
            return Node.createLeafNode(unique_L[np.argmax(counts)])

        # stopping case: all samples share one label (pure) -> leaf
        if len(unique_L) == 1:
            #print(f"{pad}[LEAF] pure | n={len(S)} | label={unique_L[0]}")
            return Node.createLeafNode(unique_L[0])

        # stopping case: reached max depth -> leaf with the majority label
        if (max_depth is not None) and (depth >= max_depth):
            #print(f"{pad}[LEAF] max depth | n={len(S)} | label={unique_L[np.argmax(counts)]}")
            return Node.createLeafNode(unique_L[np.argmax(counts)])

        # otherwise find the best way to split this subset
        split_struct = Tree.findBestSplit(S, A)

        # no useful split available -> majority-label leaf
        if split_struct is None:
            return Node.createLeafNode(unique_L[np.argmax(counts)])

        s1 = split_struct._s1
        s2 = split_struct._s2

        #print(f"{pad}[SPLIT] depth={depth} | n={len(S)} | {S.columns[split_struct._feature_index]} "
              #f"{split_struct._condidition} {split_struct._split_value} | "
              #f"gain={split_struct._info_gain:.4f} | left={len(s1)} right={len(s2)}")

        # create a decision node and recurse on both halves (left = condition true)
        return Node.createDecisionNode(split_struct._feature_index, split_struct._condidition,
                                       split_struct._split_value, self.train(s1, A, max_depth, depth + 1),
                                       self.train(s2, A, max_depth, depth + 1))


    # load a previously saved tree from "<name>.pkl"
    @staticmethod
    def load(name : str):
        with open (name+".pkl", "rb") as file:
            return pickle.load(file)


    # save a tree to "<tree name>.pkl"
    @staticmethod
    def dump(tree : Tree):
        with open (tree._name+".pkl", "wb") as file:
            pickle.dump(tree, file)

    # predict the label of one sample (a list of feature values) by walking the tree
    def predict(self ,sample : list):
        return self._root.predict(sample)

    #printing the tree structure of the Tree
    def __str__(self):
        return "\n".join(self._format(self._root, is_root=True))

    def _format(self, node, prefix="", is_last=True, label="", is_root=False):
        if is_root:
            connector = ""
        else:
            connector = "└── " if is_last else "├── "

        if node.isLeafNode():
            text = f"{label} prediction = {node._prediction}"
        else:
            text = f"{label}{self._x[node._feature_index]} {node._condition} {node._split_value}"

        lines = [prefix + connector + text]

        if not node.isLeafNode():
            if is_root:
                child_prefix = ""
            else:
                child_prefix = prefix + ("    " if is_last else "│   ")
            lines += self._format(node._left,  child_prefix, False, "[yes] ")
            lines += self._format(node._right, child_prefix, True,  "[no]  ")
        return lines

