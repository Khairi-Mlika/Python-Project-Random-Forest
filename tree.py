from purity import *
from node import *

import pickle
from copy import copy

# an object that contains all the information about the split decision
class SplitStruct:
    def __init__(self, info_gain : float = 0 , feature_index : int = 0 , condidition : str = "==" , split_value : any = 0 , s1 = None , s2 = None):
        self._info_gain = info_gain
        self._feature_index = feature_index
        self._condidition = condidition
        self._split_value = split_value
        self._s1 = s1
        self._s2 = s2

class Tree:
    def __init__(self , name , S , max_depth = None):
        self._name = name
        A = getAttrib(S)
        self._root = Tree.train(S , A , max_depth)

    @staticmethod
    def findBestSplitEntropy(S, A) -> SplitStruct:
        best_split = SplitStruct()
        best_split._info_gain = -9999

        en_s = Entropy(S)
        for att_index in A:
            current_split = SplitStruct()
            current_split._feature_index = att_index

            att_type = S.iloc[:, att_index].dtype

            if att_type in ["int64", "float64"]:
                current_split._condidition = "<="
                #
                quantiles = []
                for i in range(1, 10):
                    quantiles.append(S.iloc[:, att_index].quantile(i / 10))

                #
                for quantile in quantiles:
                    #
                    s1 = S[S.iloc[:, att_index] <= quantile]
                    s2 = S[S.iloc[:, att_index] > quantile]

                    #
                    current_split._split_value = quantile
                    current_split._s1 = s1
                    current_split._s2 = s2

                    #
                    w1 = len(s1) / len(S)
                    w2 = len(s2) / len(S)

                    #
                    current_split._info_gain = en_s - (w1 * Entropy(s1) + w2 * Entropy(s2))

                    #
                    if current_split._info_gain > best_split._info_gain:
                        best_split = copy(current_split)

            elif att_type == "bool":
                current_split._condidition = "=="
                s1 = S[S.iloc[:, att_index] == True]
                s2 = S[S.iloc[:, att_index] == False]

                current_split._split_value = True
                current_split._s1 = s1
                current_split._s2 = s2

                #
                w1 = len(s1) / len(S)
                w2 = len(s2) / len(S)

                #
                current_split._info_gain = en_s - (w1 * Entropy(s1) + w2 * Entropy(s2))

                #
                if current_split._info_gain > best_split._info_gain:
                    best_split = copy(current_split)

        return best_split

    # a function that returns the best fitting split condition (split_struct)
    # param: S -> the set | A -> the list of attribute indexes | method -> info_gain/Gini
    @staticmethod
    def findBestSplit(S, A, method: str = "info_gain") -> SplitStruct:
        if method == "info_gain":
            return Tree.findBestSplitEntropy(S, A)
        return SplitStruct()

    @staticmethod
    def train(S, A, max_depth: int | None = None, depth: int = 0):
        L = getLabels(S)
        if len(getUnique(L)) == 1:
            return Node.createLeafNode(getUnique(L)[0])
        elif len(S) <= 5:
            yes = L.count(1)
            no = L.count(0)
            return Node.createLeafNode(1 if max(yes, no) == yes else 0)
        elif max_depth is not None:
            if depth >= max_depth:
                yes = L.count(1)
                no = L.count(0)
                return Node.createLeafNode(1 if max(yes, no) == yes else 0)
            else:
                split_struct = Tree.findBestSplit(S, A)

                s1 = split_struct._s1
                s2 = split_struct._s2

                return Node.createDecisionNode(split_struct._feature_index, split_struct._condidition,
                                               split_struct._split_value, Tree.train(s1, A, max_depth, depth + 1),
                                               Tree.train(s2, A, max_depth, depth + 1))

        else:
            split_struct = Tree.findBestSplit(S, A)

            s1 = split_struct._s1
            s2 = split_struct._s2
            return Node.createDecisionNode(split_struct._feature_index, split_struct._condidition,
                                           split_struct._split_value, Tree.train(s1, A), Tree.train(s2, A))


    def createTree(self , max_depth , S):
        if(self._exist == False):
            A = getAttrib(S)
            self._root = Tree.train(S, A, max_depth)
            with open(self._name+".pkl", "wb") as file:
                pickle.dump(self._root, file)
            self._exist = True
        else:
            with open(self._name+".pkl", "rb") as file:
                self._root = pickle.load(file)

    @staticmethod
    def load(name : str):
        with open (name+".pkl", "rb") as file:
            return pickle.load(file)

    @staticmethod
    def dump(tree : Tree):
        with open (tree._name+".pkl", "wb") as file:
            pickle.dump(tree, file)


    def predict(self ,sample : list):
        return self._root.predict(sample)
