from purity import *
from node import *

import pickle
from copy import copy

# An object that holds all the information about one split decision:
# which feature, which condition, which value, the information gain,
# and the two subsets (s1 = condition true, s2 = condition false).
class SplitStruct:
    def __init__(self, info_gain : float = 0 , feature_index : int = 0 , condidition : str = "==" , split_value : any = 0 , s1 = None , s2 = None):
        self._info_gain = info_gain
        self._feature_index = feature_index
        self._condidition = condidition
        self._split_value = split_value
        self._s1 = s1
        self._s2 = s2

class Tree:
    # name: used as the file name when saving the tree
    # S: training data | max_depth: optional limit on the tree depth
    def __init__(self , name , S , max_depth = None):
        self._name = name
        A = getAttrib(S)                            # list of feature indexes
        self._root = Tree.train(S , A , max_depth)  # build the tree

    # Finds the best split using information gain (entropy based).
    # Idea: try many possible splits on every feature and keep the one
    # that reduces the entropy the most.
    #   info_gain = Entropy(S) - weighted average entropy of the two subsets
    @staticmethod
    def findBestSplitEntropy(S, A) -> SplitStruct:
        best_split = SplitStruct()
        best_split._info_gain = -9999      # start very low so any split beats it

        en_s = Entropy(S)                  # entropy before splitting
        for att_index in A:                # test every feature
            current_split = SplitStruct()
            current_split._feature_index = att_index

            att_type = S.iloc[:, att_index].dtype

            # numeric feature: split with "<=" at candidate thresholds
            if att_type in ["int64", "float64"]:
                current_split._condidition = "<="
                # candidate thresholds = the 10%, 20%, ... 90% quantiles
                quantiles = []
                for i in range(1, 10):
                    quantiles.append(S.iloc[:, att_index].quantile(i / 10))

                # try each threshold
                for quantile in quantiles:
                    # s1: rows where feature <= threshold, s2: the rest
                    s1 = S[S.iloc[:, att_index] <= quantile]
                    s2 = S[S.iloc[:, att_index] > quantile]

                    # remember this split's details
                    current_split._split_value = quantile
                    current_split._s1 = s1
                    current_split._s2 = s2

                    # weights = fraction of rows that went to each side
                    w1 = len(s1) / len(S)
                    w2 = len(s2) / len(S)

                    # information gain of this split
                    current_split._info_gain = en_s - (w1 * Entropy(s1) + w2 * Entropy(s2))

                    # keep it if it is the best so far (copy: current_split is reused)
                    if current_split._info_gain > best_split._info_gain:
                        best_split = copy(current_split)

            # boolean feature: only one possible split (True vs False)
            elif att_type == "bool":
                current_split._condidition = "=="
                s1 = S[S.iloc[:, att_index] == True]
                s2 = S[S.iloc[:, att_index] == False]

                current_split._split_value = True
                current_split._s1 = s1
                current_split._s2 = s2

                # same gain computation as above
                w1 = len(s1) / len(S)
                w2 = len(s2) / len(S)
                current_split._info_gain = en_s - (w1 * Entropy(s1) + w2 * Entropy(s2))

                if current_split._info_gain > best_split._info_gain:
                    best_split = copy(current_split)

        return best_split

    # Returns the best fitting split condition (a SplitStruct).
    # param: S -> the set | A -> the list of attribute indexes | method -> info_gain/Gini
    # (only info_gain is implemented; Gini would be added here later)
    @staticmethod
    def findBestSplit(S, A, method: str = "info_gain") -> SplitStruct:
        if method == "info_gain":
            return Tree.findBestSplitEntropy(S, A)
        return SplitStruct()

    # Builds the tree recursively.
    # Stop conditions (create a leaf):
    #   1. all labels are the same            -> leaf with that label
    #   2. 10 samples or fewer left           -> leaf with the majority label
    #   3. max depth reached                  -> leaf with the majority label
    # Otherwise: find the best split and build the left/right subtrees.
    @staticmethod
    def train(S, A, max_depth: int | None = None, depth: int = 0):
        L = getLabels(S)
        # 1. pure set: nothing left to split
        if len(getUnique(L)) == 1:
            return Node.createLeafNode(getUnique(L)[0])
        # 2. too few samples: predict the majority label (1 or 0)
        elif len(S) <= 10:
            yes = L.count(1)
            no = L.count(0)
            return Node.createLeafNode(1 if max(yes, no) == yes else 0)
        # a depth limit was given
        elif max_depth is not None:
            # 3. depth limit reached: predict the majority label
            if depth >= max_depth:
                yes = L.count(1)
                no = L.count(0)
                return Node.createLeafNode(1 if max(yes, no) == yes else 0)
            else:
                # split the data using the best condition
                split_struct = Tree.findBestSplit(S, A)

                s1 = split_struct._s1
                s2 = split_struct._s2

                # decision node; each child is built recursively with depth + 1
                return Node.createDecisionNode(split_struct._feature_index, split_struct._condidition,
                                               split_struct._split_value, Tree.train(s1, A, max_depth, depth + 1),
                                               Tree.train(s2, A, max_depth, depth + 1))

        # no depth limit: same as above but without tracking depth
        else:
            split_struct = Tree.findBestSplit(S, A)

            s1 = split_struct._s1
            s2 = split_struct._s2
            return Node.createDecisionNode(split_struct._feature_index, split_struct._condidition,
                                           split_struct._split_value, Tree.train(s1, A), Tree.train(s2, A))

    # Loads a saved tree from "<name>.pkl".
    @staticmethod
    def load(name : str):
        with open (name+".pkl", "rb") as file:
            return pickle.load(file)

    # Saves a tree to "<tree name>.pkl" so it doesn't need retraining.
    @staticmethod
    def dump(tree : Tree):
        with open (tree._name+".pkl", "wb") as file:
            pickle.dump(tree, file)

    # Predicts the label of one sample (list of feature values)
    # by starting from the root node.
    def predict(self ,sample : list):
        return self._root.predict(sample)