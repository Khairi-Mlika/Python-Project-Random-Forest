# Files

| File | Role |
| --- | --- |
| `helper.py` | Small helpers: get labels, unique values, and feature indexes |
| `purity.py` | Entropy calculation (measures how mixed the labels are) |
| `node.py` | `Node` class: decision nodes (a question) and leaf nodes (a prediction) |
| `tree.py` | `Tree` class: finds the best split and builds the tree recursively, saves/loads it with pickle |
| `randomForest.py` | `RandomForest` class: trains many trees on random data, predicts by majority vote |
| `main.py` | Loads the data, prepares it, trains the forest, prints train/test accuracy |

# How it works

1. Each tree gets its own random sample of the rows (drawn with replacement) and a random subset of the features.
2. For every feature of a tree, try possible splits:
   - numeric features: `<=` at every boundary between two different sorted values
   - boolean features: `== True`
3. Keep the split with the highest information gain.
4. Repeat on each subset until a stop condition is hit:
   - all labels are the same
   - 5 samples or fewer remain
   - `max_depth` is reached
   - no valid split exists
5. A leaf predicts the majority label of its samples.
6. To predict, a sample walks down every tree from the root to a leaf, and the label with the most votes wins.
>>>>>>> origin/version2

# Usage

```python
forest = RandomForest()                                 # create an empty forest
forest.train(training_df, getAttrib(training_df), 8)    # train it: (data, feature indexes, number of trees)
forest.predict(testing_df, training_df)                 # predict and print train/test accuracy
```

# Data preconditions

The data set must follow these rules:

1. **`Label` must be the first column.**
2. **Label values must be 0 and 1.**
2. **All features must be numbers or 0/1 (True/False).**
   - Drop text columns (like `SMILES`).
   - Do not label-encode categories. One-hot encode them instead: `pd.get_dummies(df, columns=["color"], dtype=bool)`
3. **No missing values.** Fill them or drop those rows.
4. **Train and test sets must have the same columns in the same order.**