#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import Required Libraries
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import matplotlib.pyplot as plt

from tkinter import *
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from tkinter import filedialog, messagebox
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# In[2]:


# Create main window
root = Tk()
root.title("THYROID DISEASE DATA ANALYSIS")
root.geometry("800x600")


# In[3]:


# Load dataset function
def load_data():
    global df
    file_path = filedialog.askopenfilename()
    df = pd.read_csv(file_path)
    messagebox.showinfo("Info", "Dataset Loaded Successfully")
    display_data_overview()


# In[4]:


# Display data overview
def display_data_overview():
    text.delete(1.0, END)
    text.insert(END, "Data Overview:\n")
    text.insert(END, str(df.describe().T) + "\n")
    text.insert(END, str(df.info()) + "\n")
    text.insert(END, str(df["binaryClass"].value_counts()) + "\n")


# In[5]:


# Preprocess data
def preprocess_data():
    global df
    df["binaryClass"] = df["binaryClass"].map({"P":0, "N":1})
    df = df.replace({"t":1, "f":0})
    del df["TBG"]
    df = df.replace({"?": np.NAN})
    df = df.replace({"F":1, "M":0})
    del df["referral source"]
    
    cols = df.columns[df.dtypes.eq('object')]
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    
    df['T4U measured'].fillna(df['T4U measured'].mean(), inplace=True)
    df['sex'].fillna(df['sex'].mean(), inplace=True)
    df['age'].fillna(df['age'].mean(), inplace=True)

    imputer = SimpleImputer(strategy='mean')
    df['TSH'] = imputer.fit_transform(df[['TSH']])
    df['T3'] = imputer.fit_transform(df[['T3']])
    df['TT4'] = imputer.fit_transform(df[['TT4']])
    df['T4U'] = imputer.fit_transform(df[['T4U']])
    df['FTI'] = imputer.fit_transform(df[['FTI']])
    
    messagebox.showinfo("Info", "Data Preprocessing Completed")
    display_data_overview()


# In[6]:


# Train and evaluate models
def train_evaluate_models():
    global df
    X = df.drop('binaryClass', axis=1)
    y = df['binaryClass']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    
    svm_model = SVC()
    svm_model.fit(X_train, y_train)
    y_pred_svm = svm_model.predict(X_test)
    svm_accuracy = accuracy_score(y_test, y_pred_svm)

    text.delete(1.0, END)
    text.insert(END, "Decision Tree Model\n")
    text.insert(END, f"Accuracy: {accuracy_score(y_test, y_pred_dt):.2f}\n")
    text.insert(END, classification_report(y_test, y_pred_dt) + "\n")
    text.insert(END, str(confusion_matrix(y_test, y_pred_dt)) + "\n\n")

    text.insert(END, "SVM Model\n")
    text.insert(END, f'Accuracy: {svm_accuracy:.2f}\n')
    text.insert(END, classification_report(y_test, y_pred_svm) + "\n")
    text.insert(END, str(confusion_matrix(y_test, y_pred_svm)) + "\n")
    
    models = ['Decision Tree', 'SVM']
    accuracies = [accuracy_score(y_test, y_pred_dt), svm_accuracy]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=models, y=accuracies, palette='viridis')
    plt.title('Model Comparison')
    plt.xlabel('Model')
    plt.ylabel('Accuracy Score')
    plt.show()


# In[7]:


# Create GUI components
frame = Frame(root)
frame.pack(pady=20)

load_button = Button(frame, text="Load Dataset", command=load_data)
load_button.pack(side=LEFT, padx=10)

preprocess_button = Button(frame, text="Preprocess Data", command=preprocess_data)
preprocess_button.pack(side=LEFT, padx=10)

train_button = Button(frame, text="Train & Evaluate Models", command=train_evaluate_models)
train_button.pack(side=LEFT, padx=10)

text = Text(root, height=20, width=80)
text.pack(pady=20)

root.mainloop()


# In[ ]:




