from collections import deque


# a single test applied on one edge of the tree, e.g. ("<=", 30.5) or ("==", "red")
class Condition:
    def __init__(self, operator: str, value: any):
        self._operator = operator   # one of "==", "<=", ">"
        self._value = value         # threshold / category the feature is compared against


# an edge of the tree: the condition that must hold to follow it, and the node it leads to
class Branch:
    def __init__(self, condition: Condition, child: "Node"):
        self._condition = condition
        self._child = child


# a single node of the decision tree: either a decision node (has a feature
# and one branch per outcome of the split) or a leaf node (has only a prediction)
class Node:
    def __init__(self, feature_index=None, branches=None, isLeaf=False,
                 prediction=None, majority=None):
        # the feature (column index) this node tests; None for a leaf
        self._feature_index = feature_index
        # the label returned by a leaf node; None for a decision node
        self._prediction = prediction
        # explicit flag, so a leaf whose prediction is None is still a leaf
        self._isLeaf = isLeaf
        # this node's outgoing edges (empty list for a leaf)
        self._branches = branches if branches is not None else []
        # most common label among the training samples that reached this node;
        # used by predict() when no branch matches (unseen category, NaN, ...)
        self._majority = majority

    # creates a decision node (no prediction of its own)
    @staticmethod
    def createDecisionNode(feature_index, branches, majority=None) -> "Node":
        return Node(feature_index, branches, False, None, majority)

    # creates a leaf node (only a prediction, no feature or branches)
    @staticmethod
    def createLeafNode(prediction) -> "Node":
        return Node(None, None, True, prediction)

    # true if this node tests a feature and has branches
    def isDecisionNode(self) -> bool:
        return not self._isLeaf

    # true if this node only holds a prediction
    def isLeafNode(self) -> bool:
        return self._isLeaf

    # evaluates "v1 <condition> v2"
    # works on a single value (prediction) or a whole pandas column (returns a mask)
    # add new operators here if needed
    @staticmethod
    def handleCondition(v1, v2, condition):
        if condition == "==":       # boolean / categorical features
            return v1 == v2
        elif condition == "<=":     # numeric threshold, left side
            return v1 <= v2
        elif condition == ">":      # numeric threshold, right side
            return v1 > v2
        else:
            raise ValueError("This condition is not supported")

    # predicts the label of one sample (a list of feature values)
    # by following the first branch whose condition holds
    def predict(self, sample):
        # reached a leaf: its stored label is the answer
        if self.isLeafNode():
            return self._prediction

        value = sample[self._feature_index]
        for branch in self._branches:
            cond = branch._condition
            if Node.handleCondition(value, cond._value, cond._operator):
                return branch._child.predict(sample)

        # no branch matched -> fall back to the majority label of this node
        return self._majority

    # returns a list of levels; each level is a list of nodes (breadth-first)
    def levelOrder(self):
        levels = []
        queue = deque([self])

        while queue:
            level = []

            # process exactly the nodes that are in the queue at this depth
            for _ in range(len(queue)):
                node = queue.popleft()
                level.append(node)

                if node.isDecisionNode():
                    for branch in node._branches:
                        queue.append(branch._child)

            levels.append(level)

        return levels