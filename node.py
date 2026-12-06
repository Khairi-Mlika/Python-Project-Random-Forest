from collections import deque

# a single node of the decision tree: either a decision node (has a condition
# and two children) or a leaf node (has only a prediction)
class Node:
    def __init__(self, feature_index ,condition ,split_value ,left ,right ,prediction):
        # the feature based on we are going to do the condition
        self._feature_index = feature_index
        # the condition that we are going to apply (string : requires handling)
        self._condition = condition
        # the threshhold
        self._split_value = split_value
        # this node's children
        self._left = left
        self._right = right
        # the prediction ( none if decision node / not none if leaf node )
        self._prediction = prediction

    # a function to create a decision node
    # takes all the parameters except prediction ( none by default )
    @staticmethod
    def createDecisionNode(feature_index ,condition ,split_value ,left ,right ) -> Node :
        return Node(feature_index ,condition ,split_value ,left ,right ,None)

    # a function to create a leaf node
    # takes only the prediction ( everything else is none by default )
    @staticmethod
    def createLeafNode(prediction) -> Node :
        return Node(None,None,None,None,None, prediction)

    # returns true if the current node is a decision node.
    # (doesn't have a prediction)
    def isDecisionNode(self) -> bool :
        return self._prediction is None

    #returns true if the current node is a leaf node
    # (does have a prediciton)
    def isLeafNode(self) -> bool:
        return self._prediction is not None

    # handles the condition (string)
    # helps in the creation of the tree and/or nodes
    @staticmethod
    def handleCondition(v1 , v2 , condition):
        # "==" is used for boolean features, "<=" for numeric thresholds
        # works on a single value or a whole pandas column (returns a mask)
        if condition == "==" :
            return v1 == v2
        elif condition == "<=" :
            return v1 <= v2
        else:
            raise ValueError("This condition is not supported")

    # a function to predict the outcome of a sample.
    # sample should be a list of attributes
    # add new condition-handling if needed
    def predict(self, sample):
        # reached a leaf: its stored label is the answer
        if self.isLeafNode():
            return self._prediction
        else:
            # condition true -> go left, otherwise go right (recursively)
            if Node.handleCondition(sample[self._feature_index], self._split_value , self._condition):
                return self._left.predict(sample)
            else:
                return self._right.predict(sample)

    def levelOrder(self):
        """Returns a list of levels; each level is a list of nodes."""
        # breadth-first traversal, collecting one list of nodes per depth level
        levels = []
        queue = deque([self])

        while queue:
            level = []
            for _ in range(len(queue)):  # only the nodes currently in this layer
                node = queue.popleft()
                level.append(node)
                # only decision nodes have children to visit next
                if node.isDecisionNode():
                    queue.append(node._left)
                    queue.append(node._right)
            levels.append(level)

        return levels
