#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import necessary libraries
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

get_ipython().run_line_magic('matplotlib', 'inline')
sns.set(rc={'figure.figsize': [20, 15]}, font_scale=1.4)


# In[2]:


# Load the dataset
df = pd.read_csv('hypothyroid.csv')


# In[3]:


# Initial data overview
df.describe().T
df.info()
df["binaryClass"].value_counts()


# In[4]:


# Mapping binaryClass to 0 and 1
df["binaryClass"] = df["binaryClass"].map({"P":0, "N":1})


# In[5]:


# Replacing 't' and 'f' with 1 and 0
df = df.replace({"t":1, "f":0})


# In[6]:


# Handling missing values and unnecessary columns
df['sex'].isnull().sum()
df["TBG"].value_counts()
del df["TBG"]
df = df.replace({"?": np.NAN})
df.isnull().sum()
df["sex"].value_counts()
df = df.replace({"F":1, "M":0})
df["referral source"].value_counts()
del df["referral source"]
df.info()
df["T3 measured"].value_counts()
df["TT4 measured"].value_counts()
df["FTI measured"].value_counts()
df["TBG measured"].value_counts()
df["binaryClass"].value_counts()
df.dtypes


# In[7]:


# Converting object types to numeric
cols = df.columns[df.dtypes.eq('object')]
df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
df.dtypes


# In[8]:


# Handling missing values using mean imputation
df.isnull().sum()
df['T4U measured'].fillna(df['T4U measured'].mean(), inplace=True)
df['sex'].fillna(df['sex'].mean(), inplace=True)
df['age'].fillna(df['age'].mean(), inplace=True)

imputer = SimpleImputer(strategy='mean')
df['TSH'] = imputer.fit_transform(df[['TSH']])
df['T3'] = imputer.fit_transform(df[['T3']])
df['TT4'] = imputer.fit_transform(df[['TT4']])
df['T4U'] = imputer.fit_transform(df[['T4U']])
df['FTI'] = imputer.fit_transform(df[['FTI']])
df.isnull().sum()


# In[9]:


# Data visualization
# 1. Distribution of the target variable
sns.countplot(data=df, x='binaryClass')
plt.title('Distribution of Target Variable')
plt.show()


# In[10]:


# 2. Age distribution
sns.histplot(df['age'], kde=True)
plt.title('Age Distribution')
plt.show()


# In[11]:


# 3. TSH levels
sns.histplot(df['TSH'], kde=True)
plt.title('TSH Levels')
plt.show()


# In[12]:


# 4. Correlation matrix
plt.figure(figsize=(20, 20))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()


# In[13]:


# Data Preprocessing
# Define features and target variable
X = df.drop('binaryClass', axis=1)
y = df['binaryClass']


# In[14]:


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[15]:


# Standardize the feature variables
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# In[16]:


# Model Building: Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)


# In[17]:


# Evaluate Decision Tree model
print("Decision Tree Model")
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt):.2f}")
print(classification_report(y_test, y_pred_dt))
print(confusion_matrix(y_test, y_pred_dt))


# In[18]:


# Plot feature importance
plt.figure(figsize=(12, 8))
importance = dt.feature_importances_
indices = np.argsort(importance)[::-1]
features = X.columns
plt.bar(range(X.shape[1]), importance[indices], align='center')
plt.xticks(range(X.shape[1]), [features[i] for i in indices], rotation=90)
plt.title('Feature Importances - Decision Tree')
plt.show()


# In[19]:


# Plot true vs predicted values
plt.figure(figsize=(12, 8))
plt.scatter(y_test, y_pred_dt, edgecolors=(0, 0, 0))
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'k--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted Values - Decision Tree')
plt.show()


# In[20]:


# Support Vector Machine (SVM)
svm_model = SVC()
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)
svm_accuracy = accuracy_score(y_test, y_pred_svm)


# In[21]:


# Evaluate SVM model
print("SVM Model")
print(f'Accuracy: {svm_accuracy:.2f}')
print(classification_report(y_test, y_pred_svm))
print(confusion_matrix(y_test, y_pred_svm))


# In[22]:


# ROC Curve
y_pred_proba = svm_model.decision_function(X_test)
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()


# In[23]:


# Model comparison plot
models = ['Decision Tree', 'SVM']
accuracies = [accuracy_score(y_test, y_pred_dt), svm_accuracy]

plt.figure(figsize=(10, 6))
sns.barplot(x=models, y=accuracies, palette='viridis')
plt.title('Model Comparison')
plt.xlabel('Model')
plt.ylabel('Accuracy Score')
plt.show()


# In[ ]:




