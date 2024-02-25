# -*- coding: utf-8 -*-


"""
You are required to carry out the following tasks:
a. Identify and address any issues in the dataset. Then conduct exploratory data
analysis on the dataset (10 marks)

b. Analyse the relationships between price and the other features. What are your
conclusions? (10 marks)

c. Analyse and visualise the impact of Brexit on house prices. What are your
conclusions? (10 marks)

d. Build a predictive model to estimate house prices. You need to show how to:
        • Use appropriate methods to select relevant features.
        • Split the dataset into training and testing sets.
        • Train at least 3 different prediction models.
        • Evaluate the models with the performance, and report in terms of R2 and
        RMSE.
        • Visualise the actual testing data and predicted values.
        • State your conclusions on the models.
        • Save your best model. 
"""

# Import Libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
# from imblearn.oversampling import SMOTE
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.svm import SVC
from xgboost import XGBClassifier
from solution1_functions import (eda,
                                 build_multiple_regressors,
                                 save_model_from_cross_validation)

# Get the dataset
# ---> The use of a second dataset is for making references
dataset = pd.read_csv("../../Datasets/Coursework Datasets/UK_Housing_Data.csv")
data = pd.read_csv("../../Datasets/Coursework Datasets/UK_Housing_Data.csv")

# QUESTION 1: Identify and address any issues in the dataset. Then conduct exploratory data
# analysis on the dataset

# SOLUTION:
# Exploratory data analysis
initial_eda = eda(dataset, graphs = False)

# Data cleaning and Transformation
    # --- Issues:
"""

"""
