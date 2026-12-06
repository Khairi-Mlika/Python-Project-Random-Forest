import numpy as np
from helper import *

# Shannon entropy computed directly from class counts: H = -sum(p * log2(p))
def EntropyFromCounts(counts) -> float:
    n = np.sum(counts)
    # empty set -> no impurity
    if n == 0:
        return 0
    # convert counts to class probabilities
    prob = counts / n
    # drop zero probabilities (log2(0) is undefined they contribute 0 anyway)
    prob = prob[prob > 0]
    return -np.sum(prob * np.log2(prob))

# entropy of a whole data set: count each label, then reuse the counts version
def Entropy(S) -> float:
    if (len(S) == 0):
        return 0
    L = getLabels(S)
    _, counts = np.unique(L, return_counts=True)
    return EntropyFromCounts(counts)
