import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

dataset = pd.read_csv(r'C:\Users\lenovo\Desktop\datasets\creditcard.csv')

X = dataset.drop(['Class', 'Time'], axis = 1)
y = dataset.iloc[: , -1].values

from sklearn.model_selection import train_test_split
X_train, X_test, y_train ,y_test = train_test_split(X , y ,test_size=0.25 , random_state=0, stratify=y)


from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
X_train['Amount'] = sc.fit_transform(X_train[['Amount']])
X_test['Amount'] = sc.transform(X_test[['Amount']])

#SMOTE
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=0)
X_train_smote , y_train_smote = smote.fit_resample(X_train,y_train)

from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(n_estimators=200, random_state=0 , class_weight='balanced', n_jobs=-1)
classifier.fit(X_train_smote , y_train_smote)

#tuning

y_proba = classifier.predict_proba(X_test)[:,1]
threshold = 0.3
y_pred = (y_proba >= threshold).astype(int)

from sklearn.metrics import confusion_matrix , accuracy_score
from sklearn.metrics import roc_auc_score
roc = roc_auc_score(y_test,y_proba)
matrix = confusion_matrix(y_test , y_pred)
score =  accuracy_score(y_test , y_pred)
print("roc_auc_score:\n", roc)
print("Confusion Matrix:\n", matrix)
print("Accuracy:\n",score)