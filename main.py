import pandas as pd

from randomForest import RandomForest
from tree import *

import os
from dotenv import load_dotenv

# load file paths from the .env file
load_dotenv()

# read the training and testing CSVs (paths come from environment variables)
df1 = pd.read_csv(os.getenv("TRAINING_SET"))
df2 = pd.read_csv(os.getenv("TESTING_SET"))

# the SMILES column is a text identifier, not a usable feature -> remove it
training_df = df1.drop(columns =["SMILES"])
testing_df = df2.drop(columns =["SMILES"])

# convert every binary (0/1) feature column to bool so the tree uses "==" splits
# on them (the "Label" column is left untouched)
for col in training_df.columns:
    if set(training_df[col].dropna().unique()).issubset({0, 1}) and col != "Label":
       training_df[col] = training_df[col].astype("bool")

for col in testing_df.columns:
    if set(testing_df[col].dropna().unique()).issubset({0, 1}) and col != "Label":
       testing_df[col] = testing_df[col].astype("bool")

random_forest = RandomForest()
# train a forest of 8 trees using all feature columns
random_forest.train(training_df, getAttrib(training_df) , 8 , 4)
# print training and testing accuracy
random_forest.predict(testing_df, training_df)

print("")

print("===============================")
print("===============================")
print("===============================")

print("")

print(random_forest)