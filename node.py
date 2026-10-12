class Node:
    def __init__(self, feature_index ,condition ,split_value ,left ,right ,prediction):
        # the feature based on we are going to do the condition
        self.feature_index = feature_index
        # the condition that we are going to apply (string : requires handmling)
        self.condition = condition
        # the threshhold
        self.split_value = split_value
        self.left = left
        self.right = right
        # the prediction ( none if decision node / not none if leaf node )
        self.prediction = prediction

    # a function to create a decision node
    # takes all the parameters except prediction ( none by default )
    def createDecisionNode(feature_index ,condition ,split_value ,left ,right ) -> Node :
        return Node(feature_index ,condition ,split_value ,left ,right ,None)

    # a function to create a leaf node
    # takes only the prediction ( everything else is none by default )
    def createLeafNode(prediction) -> Node :
        return Node(None,None,None,None,None, prediction)

    # a function to check only a sample.
    # sample should be a list of attributes
    # add new condition handling if needed
    def check(self, sample):
        if self.condition == "==":
            if sample[self.feature_index] == self.split_value:
                # if prediction is not None we get its value
                # else we check the prediction of the next node
                return self.left.prediction if self.left.prediction is not None else self.left.check(sample)
            else:
                # same explination as above
                return self.right.prediction if self.right.prediction is not None else self.right.check(sample)


n3 : Node = Node.createDecisionNode(0,"<=",2,Node.createLeafNode(1) , Node.createLeafNode(0))
n2 : Node = Node.createDecisionNode(1,"<=",15,n3 , Node.createLeafNode(0))
n1 : Node = Node.createDecisionNode(2,"<=",6,Node.createLeafNode(1),n2)

sample = ["RED","CAR",]

print(n1.check(sample))