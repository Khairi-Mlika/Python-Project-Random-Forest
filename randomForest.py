from tree import Tree
import random as rnd
import pickle

# an ensemble of decision trees; each tree votes and the majority wins
class RandomForest:

    def __init__(self,name):
        self._trees = []
        self._name = name

    # trains `size` trees, each on its own random sample and random feature subset
    def train(self ,S , A , size : int ,max_depth: int = 10):
        for i in range(size):
            # bootstrap sample of the rows
            Si = self.randomizeSet(S)
            # random subset of the features
            Ai = self.randomizeAttribute(A)
            # Create the Tree then train it and append it to the list of trees
            tree = Tree("tree"+str(i),Si,Ai,max_depth)
            tree.train()
            self._trees.append(tree)

    # evaluates the forest's accuracy on the training set, then on the testing set
    def predict(self , testing_df ,training_df):
        print("===============================================")
        # n counts the correct predictions
        n = 0
        for i in range(len(training_df)):
            sample = training_df.iloc[i]
            # remember the true label, then remove it from the features
            l = sample["Label"]
            sample.drop(columns=["Label"], inplace=True)
            # p maps each predicted label -> number of trees that voted for it
            p = {}
            for tree in self._trees:
                s = tree.predict(sample.to_list())
                p[s] = p.get(s, 0) + 1
            # majority vote: correct if the most-voted label equals the true label
            if l == max(p,key=p.get):
                n += 1

        print("total samples : " + str(len(training_df)))
        print("number of correct predictions : " + str(n))
        print("training Accuracy : " + str(round((n / len(training_df)) * 100, 2)) + "%")

        print("===============================================")
        # same procedure repeated for the testing set
        n = 0
        for i in range(len(testing_df)):
            sample = testing_df.iloc[i]
            l = sample["Label"]
            sample.drop(columns=["Label"], inplace=True)
            p = {}
            for tree in self._trees:
                s = tree.predict(sample.to_list())
                p[s] = p.get(s, 0) + 1
            if l == max(p,key=p.get):
                n += 1

        print("total samples : " + str(len(testing_df)))
        print("number of correct predictions : " + str(n))
        print("testing Accuracy : " + str(round((n / len(testing_df)) * 100, 2)) + "%")

    # bootstrap sampling: draw len(S) rows with replacement
    @staticmethod
    def randomizeSet(S):
        return S.sample(frac=1, replace=True, random_state=rnd.randint(0, 2**32 - 1)).reset_index(drop=True)

    # pick a random number of features (between half and all-but-one) and sample them
    @staticmethod
    def randomizeAttribute(A):
        n = rnd.randint(len(A)//2, len(A) - 1)
        return rnd.sample(sorted(A),n)

    # iterates over all trees and prints them one by one
    def __str__(self):
        parts = []
        i = 1
        for tree in self._trees:
            parts.append("")
            parts.append(f"====== Tree N°{i} ======")
            parts.append("")
            parts.append(str(tree))
            i+=1
        return "\n".join(parts)

    @staticmethod
    def load(name : str):
        with open(name+".pkl" , "rb") as file:
            return pickle.load(file)

    @staticmethod
    def dump(forest : RandomForest):
        with open(forest._name+".pkl","wb") as file:
            pickle.dump(forest,file)