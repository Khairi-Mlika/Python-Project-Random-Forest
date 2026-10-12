class Node:
    def __init__(self, feature_index ,condition ,split_value ,left ,right ,prediction):
        # the feature based on we are going to do the condition
        self.feature_index = feature_index
        # the condition that we are going to apply (string : requires handmling)
        self.condition = condition
        # the threshhold
        self.split_value = split_value
        # this node's children
        self.left = left
        self.right = right
        # the prediction ( none if decision node / not none if leaf node )
        self.prediction = prediction

    # a function to create a decision node
    # takes all the parameters except prediction ( none by default )
    @classmethod
    def createDecisionNode(feature_index ,condition ,split_value ,left ,right ) -> Node :
        return Node(feature_index ,condition ,split_value ,left ,right ,None)

    # a function to create a leaf node
    # takes only the prediction ( everything else is none by default )
    @classmethod
    def createLeafNode(prediction) -> Node :
        return Node(None,None,None,None,None, prediction)

    # returns true if the current node is a decision node.
    # (doesn't have a prediction)
    def isDecisionNode(self) -> bool :
        return self.prediction is None

    #returns true if the current node is a leaf node
    # (does have a prediciton)
    def isLeafNode(self) -> bool:
        return self.prediction is not None

    # a function to check only a sample.
    # sample should be a list of attributes
    # add new condition handling if needed
    def predict(self, sample):
        if self.isLeafNode():
            return self.prediction
        else:
            if self.condition == "==":
                if sample[self.feature_index] == self.split_value:
                    return self.left.check(sample)
                else:
                    return self.right.check(sample)

