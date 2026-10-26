import pandas as pd
import time

import tree
from tree import *

import time
import cupy as cp

#====================================================================
#========================== Main Class ============================
#====================================================================

df1 = pd.read_csv("C:/Users/lenovo/Downloads/drug_induced_autoimmunity_prediction/DIA_trainingset_RDKit_descriptors.csv")
df2 = pd.read_csv("C:/Users/lenovo/Downloads/drug_induced_autoimmunity_prediction/DIA_testset_RDKit_descriptors.csv")

training_df = df1.drop(columns =["SMILES"])
testing_df = df2.drop(columns =["SMILES"])


for col in training_df.columns:
    if set(training_df[col].dropna().unique()).issubset({0, 1}) and col != "Label":
       training_df[col] = training_df[col].astype("bool")

for col in testing_df.columns:
    if set(testing_df[col].dropna().unique()).issubset({0, 1}) and col != "Label":
       testing_df[col] = testing_df[col].astype("bool")



start = time.perf_counter()

tree = Tree("tree1", training_df, 8)

cp.cuda.Stream.null.synchronize()

end = time.perf_counter()

print("GPU training time:", end - start, "seconds")

Tree.dump(tree)
#tree=Tree.load("tree1")

n = 0
for i in range(len(training_df)):
    sample = training_df.iloc[i]
    l = sample["Label"]
    p = tree.predict(sample.to_list())
    if l == p :
        n += 1

print("total samples : "+ str(len(training_df)))
print("number of correct predictions : " + str(n))
print("training Accuracy : " + str(round((n/len(training_df))*100 , 2)) + "%")

print("===============================================")
n = 0
for i in range(len(testing_df)):
    sample = testing_df.iloc[i]
    l = sample["Label"]
    p = tree.predict(sample.to_list())
    if l == p :
        n += 1

print("total samples : "+ str(len(testing_df)))
print("number of correct predictions : " + str(n))
print("testing Accuracy : " + str(round((n/len(testing_df))*100 , 2)) + "%")