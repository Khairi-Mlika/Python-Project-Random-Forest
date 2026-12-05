from math import log
from helper import *

# Returns the probability of one label value inside the whole labels list:
# (how many times it appears) / (total number of labels)
def countAttribProb(L : list , n : int ,a : any) -> float:
    return L.count(a) / n

# Computes the entropy of a data set S (a measure of impurity).
# Formula: H(S) = - sum( p * log2(p) ) over every distinct label value.
#   - entropy = 0  -> all rows have the same label (pure set)
#   - entropy = 1  -> labels are evenly mixed (for 2 classes)
def Entropy(S) -> float:
    L = getLabels(S)          # all labels of the set
    n = len(L)                # number of rows
    sum = 0
    for value in getUnique(L):                 # go over each distinct label
        prob = countAttribProb(L,n,value)      # its probability in the set
        sum -= prob*log(prob,2)                # add its contribution
    return sum