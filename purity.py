from math import log
from helper import *

#====================================================================
#========================= Purity Class =============================
#====================================================================

# a function that returns the prob of a certain label value inside the whole labels list
def countAttribProb(L : list , n : int ,a : any) -> float:
    return L.count(a) / n

def Entropy(S) -> float:
    L = getLabels(S)
    n = len(L)
    sum = 0
    for value in getUnique(L):
        prob = countAttribProb(L,n,value)
        sum -= prob*log(prob,2)
    return sum