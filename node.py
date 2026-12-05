# One node of the decision tree.
# A node is either:
#   - a decision node: asks a question about one feature and has 2 children
#   - a leaf node: holds the final prediction and has no children
class Node:
    def __init__(self, feature_index ,condition ,split_value ,left ,right ,prediction):
        # the feature (column index) the question is asked about
        self._feature_index = feature_index
        # the type of comparison to apply, as a string ("==" or "<=")
        self._condition = condition
        # the threshold / value the feature is compared with
        self._split_value = split_value
        # this node's children: left = condition true, right = condition false
        self._left = left
        self._right = right
        # the prediction (None if decision node / not None if leaf node)
        self._prediction = prediction

    # Creates a decision node.
    # Takes everything except the prediction (which is None).
    @staticmethod
    def createDecisionNode(feature_index ,condition ,split_value ,left ,right ) -> Node :
        return Node(feature_index ,condition ,split_value ,left ,right ,None)

    # Creates a leaf node.
    # Takes only the prediction (everything else is None).
    @staticmethod
    def createLeafNode(prediction) -> Node :
        return Node(None,None,None,None,None, prediction)

    # True if this node is a decision node (it has no prediction).
    def isDecisionNode(self) -> bool :
        return self._prediction is None

    # True if this node is a leaf node (it has a prediction).
    def isLeafNode(self) -> bool:
        return self._prediction is not None

    # Turns the condition string into a real comparison.
    # v1 = the sample's value, v2 = the split value.
    # Add a new "elif" here to support more conditions.
    @staticmethod
    def handleCondition(v1 , v2 , condition):
        if condition == "==" :
            return v1 == v2
        elif condition == "<=" :
            return v1 <= v2
        else:
            raise ValueError("This condition is not supported")

    # Predicts the label of one sample (a list of feature values).
    # Walks down the tree recursively until a leaf is reached.
    def predict(self, sample):
        # leaf: we have the answer
        if self.isLeafNode():
            return self._prediction
        else:
            # decision node: test the sample's feature value
            if Node.handleCondition(sample[self._feature_index], self._split_value , self._condition):
                return self._left.predict(sample)    # condition true  -> go left
            else:
                return self._right.predict(sample)   # condition false -> go right