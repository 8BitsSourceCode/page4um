import pandas as pd
import math

df = pd.read_csv("play_tennis.csv")

def entropy(col):
    p = col.value_counts(normalize=True)
    return -sum(p * p.apply(lambda x: math.log2(x)))

def gain(data, attr):
    return entropy(data['Play']) - sum(
        (len(data[data[attr]==v])/len(data)) * entropy(data[data[attr]==v]['Play'])
        for v in data[attr].unique()
    )

def id3(data, features):
    if len(data['Play'].unique()) == 1:
        return data['Play'].iloc[0]
    
    best = max(features, key=lambda x: gain(data, x))
    tree = {best:{}}
    
    for v in data[best].unique():
        sub = data[data[best]==v]
        if sub.empty:
            tree[best][v] = data['Play'].mode()[0]
        else:
            rem = [f for f in features if f != best]
            tree[best][v] = id3(sub, rem)
    
    return tree

features = list(df.columns[:-1])
tree = id3(df, features)

print("Decision Tree:")
print(tree)

def predict(sample, tree):
    for k in tree:
        val = tree[k].get(sample[k])
        return predict(sample, val) if isinstance(val, dict) else val

sample = {'Outlook':'Sunny','Temperature':'Cool','Humidity':'High','Wind':'Strong'}

print("\nSample:", sample)
print("Prediction:", predict(sample, tree))