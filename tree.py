
from purity import *
from node import *

import pickle
from copy import copy
import os

import pandas as pd
import cupy as cp


# An object that contains all the information about the split decision
class SplitStruct:
    def __init__(
        self,
        info_gain: float = 0,
        feature_index: int = 0,
        condidition: str = "==",
        split_value=None,
        s1=None,
        s2=None
    ):
        self._info_gain = info_gain
        self._feature_index = feature_index
        self._condidition = condidition
        self._split_value = split_value
        self._s1 = s1
        self._s2 = s2


class Tree:

    def __init__(self, name, S, max_depth=None):
        self._name = name
        self._exist = False

        A = getAttrib(S)
        self._root = Tree.train(S, A, max_depth)

    # ====================================================
    # ORIGINAL CPU ENTROPY FUNCTION
    # ====================================================

    @staticmethod
    def findBestSplitEntropy(S, A) -> SplitStruct:
        best_split = SplitStruct()
        best_split._info_gain = float("-inf")

        en_s = Entropy(S)

        for att_index in A:
            current_split = SplitStruct()
            current_split._feature_index = att_index

            att_type = S.iloc[:, att_index].dtype

            if att_type in ["int64", "float64"]:
                current_split._condidition = "<="

                quantiles = []

                for i in range(1, 10):
                    quantiles.append(
                        S.iloc[:, att_index].quantile(i / 10)
                    )

                for quantile in quantiles:
                    s1 = S[S.iloc[:, att_index] <= quantile]
                    s2 = S[S.iloc[:, att_index] > quantile]

                    if len(s1) == 0 or len(s2) == 0:
                        continue

                    current_split._split_value = quantile
                    current_split._s1 = s1
                    current_split._s2 = s2

                    w1 = len(s1) / len(S)
                    w2 = len(s2) / len(S)

                    current_split._info_gain = en_s - (
                        w1 * Entropy(s1) +
                        w2 * Entropy(s2)
                    )

                    if current_split._info_gain > best_split._info_gain:
                        best_split = copy(current_split)

            elif att_type == "bool":
                current_split._condidition = "=="

                s1 = S[S.iloc[:, att_index] == True]
                s2 = S[S.iloc[:, att_index] == False]

                if len(s1) == 0 or len(s2) == 0:
                    continue

                current_split._split_value = True
                current_split._s1 = s1
                current_split._s2 = s2

                w1 = len(s1) / len(S)
                w2 = len(s2) / len(S)

                current_split._info_gain = en_s - (
                    w1 * Entropy(s1) +
                    w2 * Entropy(s2)
                )

                if current_split._info_gain > best_split._info_gain:
                    best_split = copy(current_split)

        return best_split

    # ====================================================
    # GPU ENTROPY CALCULATION
    # ====================================================

    @staticmethod
    def entropyGPU(positive, count):
        count = cp.maximum(count, 1)

        p = positive / count
        q = 1.0 - p

        entropy = -(
            p * cp.log2(cp.maximum(p, 1e-15)) +
            q * cp.log2(cp.maximum(q, 1e-15))
        )

        return entropy

    # ====================================================
    # FIND BEST SPLIT USING NVIDIA GPU
    # ====================================================

    @staticmethod
    def findBestSplitEntropyGPU(S, A) -> SplitStruct:

        best_split = SplitStruct()
        best_split._info_gain = float("-inf")

        n = len(S)

        if n < 2:
            return best_split

        # Transfer labels from CPU to GPU
        labels = cp.asarray(
            getLabels(S),
            dtype=cp.int32
        )

        # Binary classification only
        valid_labels = cp.all(
            (labels == 0) | (labels == 1)
        )

        if not bool(valid_labels.item()):
            raise ValueError(
                "GPU version supports binary labels 0 and 1."
            )

        total_positive = cp.sum(labels)

        parent_entropy = Tree.entropyGPU(
            total_positive, n
        )

        for att_index in A:

            column = S.iloc[:, att_index]

            if column.isna().any():
                raise ValueError(
                    "Missing values must be handled before training."
                )

            is_bool = pd.api.types.is_bool_dtype(column.dtype)
            is_numeric = pd.api.types.is_numeric_dtype(column.dtype)

            if not (is_bool or is_numeric):
                continue

            # Transfer feature values to GPU
            values = cp.asarray(
                column.to_numpy(),
                dtype=cp.float64
            )

            # GPU sorting
            order = cp.argsort(values)

            sorted_values = values[order]
            sorted_labels = labels[order]

            # GPU cumulative sum
            cumulative_positive = cp.cumsum(
                sorted_labels
            )

            if is_bool:
                thresholds = cp.asarray(
                    [0.0], dtype=cp.float64
                )
            else:
                # Same quantile grid as original code
                quantiles = cp.arange(
                    1, 10, dtype=cp.float64
                ) / 10.0

                thresholds = cp.unique(
                    cp.quantile(sorted_values, quantiles)
                )

            # GPU search for split positions
            left_n = cp.searchsorted(
                sorted_values,
                thresholds,
                side="right"
            )

            valid = (left_n > 0) & (left_n < n)

            if not bool(cp.any(valid).item()):
                continue

            thresholds = thresholds[valid]
            left_n = left_n[valid]
            right_n = n - left_n

            # Class counts
            left_positive = cumulative_positive[
                left_n - 1
            ]

            right_positive = (
                total_positive - left_positive
            )

            # GPU entropy calculations
            entropy_left = Tree.entropyGPU(
                left_positive, left_n
            )

            entropy_right = Tree.entropyGPU(
                right_positive, right_n
            )

            # Information gain
            information_gain = parent_entropy - (
                (left_n / n) * entropy_left +
                (right_n / n) * entropy_right
            )

            # Find the maximum gain on GPU
            best_index = int(
                cp.argmax(information_gain).item()
            )

            current_gain = float(
                information_gain[best_index].item()
            )

            if current_gain > best_split._info_gain:

                threshold = float(
                    thresholds[best_index].item()
                )

                best_split._info_gain = current_gain
                best_split._feature_index = att_index

                if is_bool:
                    best_split._condidition = "=="
                    best_split._split_value = True

                    mask = column == True

                else:
                    best_split._condidition = "<="
                    best_split._split_value = threshold

                    mask = column <= threshold

                best_split._s1 = S[mask]
                best_split._s2 = S[~mask]

        return best_split

    # ====================================================
    # SPLIT SELECTION
    # ====================================================

    @staticmethod
    def findBestSplit(
        S, A, method: str = "info_gain"
    ) -> SplitStruct:

        if method == "info_gain":
            return Tree.findBestSplitEntropyGPU(S, A)

        return SplitStruct()

    # ====================================================
    # TREE TRAINING
    # ====================================================

    @staticmethod
    def train(
        S,
        A,
        max_depth: int | None = None,
        depth: int = 0
    ):

        L = getLabels(S)

        if len(S) == 0:
            raise ValueError("Cannot train on an empty dataset.")

        # Pure node
        if len(getUnique(L)) == 1:
            return Node.createLeafNode(
                getUnique(L)[0]
            )

        # Small dataset
        if len(S) <= 8:
            yes = L.count(1)
            no = L.count(0)

            return Node.createLeafNode(
                1 if yes >= no else 0
            )

        # Maximum depth reached
        if max_depth is not None and depth >= max_depth:
            yes = L.count(1)
            no = L.count(0)

            return Node.createLeafNode(
                1 if yes >= no else 0
            )

        # GPU best split calculation
        split_struct = Tree.findBestSplit(S, A)

        s1 = split_struct._s1
        s2 = split_struct._s2

        # No valid split
        if s1 is None or s2 is None:
            yes = L.count(1)
            no = L.count(0)

            return Node.createLeafNode(
                1 if yes >= no else 0
            )

        # Create decision node recursively
        return Node.createDecisionNode(
            split_struct._feature_index,
            split_struct._condidition,
            split_struct._split_value,

            Tree.train(
                s1,
                A,
                max_depth,
                depth + 1
            ),

            Tree.train(
                s2,
                A,
                max_depth,
                depth + 1
            )
        )

    # ====================================================
    # CREATE TREE
    # ====================================================

    def createTree(self, max_depth, S):

        if self._exist is False:

            A = getAttrib(S)

            self._root = Tree.train(
                S, A, max_depth
            )

            with open(
                self._name + ".pkl", "wb"
            ) as file:
                pickle.dump(self._root, file)

            self._exist = True

        else:

            with open(
                self._name + ".pkl", "rb"
            ) as file:
                self._root = pickle.load(file)

    # ====================================================
    # LOAD TREE
    # ====================================================

    @staticmethod
    def load(name: str):

        with open(name + ".pkl", "rb") as file:
            return pickle.load(file)

    # ====================================================
    # DUMP TREE
    # ====================================================

    @staticmethod
    def dump(tree: "Tree"):

        with open(
            tree._name + ".pkl", "wb"
        ) as file:
            pickle.dump(tree, file)

    # ====================================================
    # PREDICTION
    # ====================================================

    def predict(self, sample: list):
        return self._root.predict(sample)
