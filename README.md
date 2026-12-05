

# Files

| File | Role |
|------|------|
| `helper.py` | Small helpers: get labels, unique values, and feature indexes |
| `purity.py` | Entropy calculation (measures how mixed the labels are) |
| `node.py` | `Node` class: decision nodes (a question) and leaf nodes (a prediction) |
| `tree.py` | `Tree` class: finds the best split, builds the tree recursively, saves/loads it with pickle |
| `main.py` | Loads the data, prepares it, loads a trained tree, prints train/test accuracy |

# How it works

1. For every feature, try possible splits:
   - numeric features: `<=` at the 10%, 20% ... 90% quantiles
   - boolean features: `== True`
2. Keep the split with the highest information gain.
3. Repeat on each subset until a stop condition is hit:
   - all labels are the same
   - 10 samples or fewer remain
   - `max_depth` is reached
4. A leaf predicts the majority label (0 or 1).
5. To predict, a sample walks down the tree from the root to a leaf.

# Usage

```python
tree = Tree("tree1", training_df, 8)   # train (name, data, max depth)
Tree.dump(tree)                        # save to tree1.pkl
tree = Tree.load("tree1")              # load it back
tree.predict(sample)                   # sample = list of feature values
```

# Data preconditions

The data set must follow these rules:

1. **`Label` must be the first column.**
2. **Label values must be 0 and 1.**
3. **All features must be numbers or True/False.**
   - Drop text columns (like `SMILES`).
   - Do not label-encode categories. One-hot encode them instead:
     `pd.get_dummies(df, columns=["color"], dtype=bool)`
4. **No missing values.** Fill them or drop those rows.
5. **Train and test sets must have the same columns in the same order.**
