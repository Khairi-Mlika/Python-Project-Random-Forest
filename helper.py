#====================================================================
#=====================  Helper Class ================================
#====================================================================

# a function that returns a list of all possible labels in a sub-set
def getLabels(S) -> list:
    return S["Label"].tolist()

# a function that takes the list of labels ( gnerated wuth get labels )
# and then returns the unique values only
def getUnique(L) -> list :
    return list(set(L))

# a function that returns a list of all the attributs in a data frame
def getAttrib(S):
    temp = S.drop(columns =["Label"] , inplace=False)
    temp_list = temp.columns.values.tolist()
    return [i + 1 for i in range(len(temp_list))]