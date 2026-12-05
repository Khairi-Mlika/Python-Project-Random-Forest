import pandas as pd
import time
from tree import *

# load the training and testing data sets
df1 = pd.read_csv("C:/Users/Khairi/Downloads/drug_induced_autoimmunity_prediction/DIA_trainingset_RDKit_descriptors.csv")
df2 = pd.read_csv("C:/Users/Khairi/Downloads/drug_induced_autoimmunity_prediction/DIA_testset_RDKit_descriptors.csv")

# the SMILES column is just text (molecule name), not usable as a feature
training_df = df1.drop(columns =["SMILES"])
testing_df = df2.drop(columns =["SMILES"])

# convert every column that only contains 0/1 into a boolean column
# (the tree handles bool features with "==" splits); the label stays numeric
for col in training_df.columns:
    if set(training_df[col].dropna().unique()).issubset({0, 1}) and col != "Label":
       training_df[col] = training_df[col].astype("bool")

for col in testing_df.columns:
    if set(testing_df[col].dropna().unique()).issubset({0, 1}) and col != "Label":
       testing_df[col] = testing_df[col].astype("bool")

# train a tree (max depth 8) and save it
tree = Tree("tree1" , training_df , 8)
Tree.dump(tree)

# load the previously saved tree
#tree = Tree.load("tree1")

# ---------- evaluate on the training set ----------
n = 0                                               # counter of correct predictions
for i in range(len(training_df)):
    sample = training_df.iloc[i]                    # one row
    l = sample["Label"]                             # the true label
    sample.drop(columns=["Label"], inplace=True)    # remove label so it isn't a feature
    p = tree.predict(sample.to_list())              # the tree's prediction
    if l == p :
        n += 1

print("total samples : "+ str(len(training_df)))
print("number of correct predictions : " + str(n))
print("training Accuracy : " + str(round((n/len(training_df))*100 , 2)) + "%")

print("===============================================")
# ---------- evaluate on the test set (data the tree never saw) ----------
n = 0
for i in range(len(testing_df)):
    sample = testing_df.iloc[i]
    l = sample["Label"]
    sample.drop(columns =["Label"] , inplace=True)
    p = tree.predict(sample.to_list())
    if l == p :
        n += 1

print("total samples : "+ str(len(testing_df)))
print("number of correct predictions : " + str(n))
print("testing Accuracy : " + str(round((n/len(testing_df))*100 , 2)) + "%")