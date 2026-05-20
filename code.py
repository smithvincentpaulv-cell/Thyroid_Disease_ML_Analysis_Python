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
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

%matplotlib inline
sns.set(rc={'figure.figsize': [20, 15]}, font_scale=1.4)

# Load the dataset
df = pd.read_csv('hypothyroid.csv')

# Initial data overview
df.describe().T
df.info()
df["binaryClass"].value_counts()

# Mapping binaryClass to 0 and 1
df["binaryClass"] = df["binaryClass"].map({"P":0, "N":1})

# Replacing 't' and 'f' with 1 and 0
df = df.replace({"t":1, "f":0})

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

# Converting object types to numeric
cols = df.columns[df.dtypes.eq('object')]
df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
df.dtypes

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

# Data visualization
# 1. Distribution of the target variable
sns.countplot(data=df, x='binaryClass')
plt.title('Distribution of Target Variable')
plt.show()

# 2. Age distribution
sns.histplot(df['age'], kde=True)
plt.title('Age Distribution')
plt.show()

# 3. TSH levels
sns.histplot(df['TSH'], kde=True)
plt.title('TSH Levels')
plt.show()

# 4. Correlation matrix
plt.figure(figsize=(20, 20))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# Data Preprocessing
# Define features and target variable
X = df.drop('binaryClass', axis=1)
y = df['binaryClass']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the feature variables
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Apply SMOTE to balance the classes in the training set
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Hyperparameter tuning for Decision Tree
dt_params = {
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_params, cv=5, n_jobs=-1)
dt_grid.fit(X_train_smote, y_train_smote)
y_pred_dt_tuned = dt_grid.predict(X_test)

# Evaluate tuned Decision Tree model
print("Tuned Decision Tree Model")
print(f"Best Parameters: {dt_grid.best_params_}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt_tuned):.2f}")
print(classification_report(y_test, y_pred_dt_tuned))
print(confusion_matrix(y_test, y_pred_dt_tuned))

# Plot feature importance for tuned model
plt.figure(figsize=(12, 8))
importance = dt_grid.best_estimator_.feature_importances_
indices = np.argsort(importance)[::-1]
features = X.columns
plt.bar(range(X.shape[1]), importance[indices], align='center')
plt.xticks(range(X.shape[1]), [features[i] for i in indices], rotation=90)
plt.title('Feature Importances - Tuned Decision Tree')
plt.show()

# Hyperparameter tuning for SVM
svm_params = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto'],
    'kernel': ['linear', 'rbf']
}

svm_grid = GridSearchCV(SVC(), svm_params, cv=5, n_jobs=-1)
svm_grid.fit(X_train_smote, y_train_smote)
y_pred_svm_tuned = svm_grid.predict(X_test)

# Evaluate tuned SVM model
print("Tuned SVM Model")
print(f"Best Parameters: {svm_grid.best_params_}")
print(f'Accuracy: {accuracy_score(y_test, y_pred_svm_tuned):.2f}')
print(classification_report(y_test, y_pred_svm_tuned))
print(confusion_matrix(y_test, y_pred_svm_tuned))

# ROC Curve for tuned SVM
y_pred_proba_svm_tuned = svm_grid.decision_function(X_test)
fpr_svm_tuned, tpr_svm_tuned, _ = roc_curve(y_test, y_pred_proba_svm_tuned)
roc_auc_svm_tuned = auc(fpr_svm_tuned, tpr_svm_tuned)

plt.figure(figsize=(10, 8))
plt.plot(fpr_svm_tuned, tpr_svm_tuned, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc_svm_tuned:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Tuned SVM')
plt.legend(loc='lower right')
plt.show()

# Model comparison plot after tuning
models = ['Decision Tree (Tuned)', 'SVM (Tuned)']
accuracies = [accuracy_score(y_test, y_pred_dt_tuned), accuracy_score(y_test, y_pred_svm_tuned)]

plt.figure(figsize=(10, 6))
sns.barplot(x=models, y=accuracies, palette='viridis')
plt.title('Model Comparison After Tuning')
plt.xlabel('Model')
plt.ylabel('Accuracy Score')
plt.show()
