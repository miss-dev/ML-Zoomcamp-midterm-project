import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
import pickle

# Loading and checking data
data = pd.read_csv('Student_Performance.csv')

df = data.copy()

# Data prep 
df.columns = df.columns.str.lower().str.replace(' ', '_')

df['extracurricular_activities'] = df['extracurricular_activities'].map({'Yes': 1, 'No': 0})

# Defining features and target variables 
X = df.drop('performance_index', axis = 1)
y = df['performance_index']

# Splitting into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 7)

def get_weights(X, y, r = 0.1):
    # stacking a column of ones for the bias term, w0
    ones = np.ones(X.shape[0])
    X = np.column_stack([ones, X])

    # transposing X
    XTX = X.T.dot(X)

    # regularization
    XTX = XTX + r * np.eye(XTX.shape[0])

    XTX_inv = np.linalg.inv(XTX)

    w = XTX_inv.dot(X.T).dot(y)

    return w[0], w[1:]

w0, w = get_weights(X_train, y_train, r = 0.1)

r = 0.1 # winning regularization factor 

w0, w = get_weights(X_train, y_train, r = r)

y_pred = w0 + X_test.dot(w)

rmse = root_mean_squared_error(y_test, y_pred)

print(rmse)

# saving the model as a bin file
with open('model.bin', 'wb') as f_out:
    pickle.dump((w0, w), f_out)
