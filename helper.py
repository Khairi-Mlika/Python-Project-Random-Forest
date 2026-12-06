import numpy as np

# a function that returns a list of all possible labels in a sub-set
def getLabels(S):
    # pull the "Label" column out of the DataFrame as a numpy array
    return S["Label"].to_numpy()

# a function that takes the list of labels ( gnerated wuth get labels )
# and then returns the unique values only
def getUnique(L):
    # np.unique also sorts the values
    return np.unique(L)

# a function that returns a list of all the attributs in a data frame
def getAttrib(S):
    # drop the label column so only the features remain (original df untouched)
    temp = S.drop(columns =["Label"] , inplace=False)
    temp_list = temp.columns.values.tolist()
    # return column positions 1..n (assumes "Label" is column 0,
    # so feature i lives at position i when used with .iloc)
    return [i + 1 for i in range(len(temp_list))]