# Returns the list of all labels (the "Label" column) of a data set S.
# Duplicates are kept: one label per row.
def getLabels(S) -> list:
    return S["Label"].tolist()

# Takes the list of labels (generated with getLabels)
# and returns the distinct values only (set removes duplicates).
def getUnique(L) -> list :
    return list(set(L))

# Returns the list of attribute (feature) indexes of a data frame.
# The "Label" column is removed first because it is the target, not a feature.
def getAttrib(S):
    # copy of the data without the label column
    temp = S.drop(columns =["Label"] , inplace=False)
    # names of the remaining columns
    temp_list = temp.columns.values.tolist()
    # indexes start at 1 (not 0): this assumes "Label" is column 0 in the
    # original data frame, so the real features sit at positions 1..n
    return [i + 1 for i in range(len(temp_list))]