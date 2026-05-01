import pandas as pd
import math

# Step 1: Dataset inside program (Play Tennis)
data = {
    'Outlook': ['Sunny','Sunny','Overcast','Rain','Rain','Rain','Overcast','Sunny','Sunny','Rain','Sunny','Overcast','Overcast','Rain'],
    'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool','Mild','Hot','Cool','Mild','Mild','Mild','Hot','Mild'],
    'Humidity': ['High','High','High','High','Normal','Normal','Normal','High','Normal','Normal','Normal','High','Normal','High'],
    'Wind': ['Weak','Strong','Weak','Weak','Weak','Strong','Strong','Weak','Weak','Weak','Strong','Strong','Weak','Strong'],
    'Play': ['No','No','Yes','Yes','Yes','No','Yes','No','Yes','Yes','Yes','Yes','Yes','No']
}

df = pd.DataFrame(data)

# Step 2: Entropy function
def entropy(col):
    p = col.value_counts(normalize=True)
    return -sum(p * p.apply(lambda x: math.log2(x)))

# Step 3: Information Gain
def gain(data, attr):
    return entropy(data['Play']) - sum(
        (len(data[data[attr]==v])/len(data)) * entropy(data[data[attr]==v]['Play'])
        for v in data[attr].unique()
    )

# Step 4: ID3 Algorithm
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

# Step 5: Build tree
features = list(df.columns[:-1])
tree = id3(df, features)

print("Decision Tree:")
print(tree)

# Step 6: Prediction function
def predict(sample, tree):
    for k in tree:
        val = tree[k].get(sample[k])
        return predict(sample, val) if isinstance(val, dict) else val

# Step 7: New sample
sample = {'Outlook':'Sunny','Temperature':'Cool','Humidity':'High','Wind':'Strong'}

print("\nSample:", sample)
print("Prediction:", predict(sample, tree))