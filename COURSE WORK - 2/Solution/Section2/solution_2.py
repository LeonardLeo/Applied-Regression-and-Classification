# -*- coding: utf-8 -*-


"""
You are required to carry out the following tasks:
a. Conduct exploratory data analysis on the datasets and identify and address if
there are any issues. (10 marks)

b. Build a classifier for bean type (Class) with relevant features: (20 marks)
    • Train at least 3 different classification models.
    • Evaluate the performances of your chosen trained models on a test data
    and report the performances.
    • Record all performances in terms of accuracy (ACC) and other relevant
    metrics.
    • State your conclusions on the models.
    • Save your selected model/classifiers.

c. Investigate further by using ensemble methods. (10 marks)
    • Study at least 2 ensemble methods to identify if the classification
    performances can be improved by comparing results of ensemble methods
    and results in Q2b.
    • Report your findings.
    • Save the best classifiers (if any).
"""

# Import Libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.svm import SVC
from xgboost import XGBClassifier
from solution2_functions import (eda,
                                 build_multiple_classifiers,
                                 save_model_from_cross_validation)

# Get the dataset
# ---> The use of a second dataset is for making references
dataset = pd.read_excel("../../Datasets/Coursework Datasets/Dry_Beans_Data.xlsx")
data = pd.read_excel("../../Datasets/Coursework Datasets/Dry_Beans_Data.xlsx")

# Exploratory data analysis
initial_eda = eda(dataset, graphs = False)

# Data cleaning and Transformation
# QUESTION 1: Conduct exploratory data analysis on the datasets and identify 
# and address if there are any issues. 

# SOLUTION:
    # --- Issues:
"""
1) Bean ID is given as an Integer ---> Should be Object
    
2) The Bean ID column has no predictive capacity for our model given it does
exactly the same job as our index in the data.

3) In our initial exploration of our dataset, we notice class imbalance in our
dependent variable "Class". We note that we have 522 data points that help us
understand the BOMBAY beans class which is the minority class and we have over
3500 data points explaining DERMASON bean which is the highest majority class.
Observing the two classes, BOMBAY bean class is less than 15% of the DERMASON
bean class highlighting the huge class imbalance. ---> To fix this, consider 
techniques such as SMOTE, Random Over Sampling, Random Under Sampling, or 
a Stratified approach when splitting the data into train and test sets. 

NOTE: The class imbalance exists across all categories however, I am using the 
highest and lowest classes to make my case of imbalance among classes.

4) We have too many correlated features and risk issue of multicollinearity among
our features. ---> To fix this, consider Feature Selection, Feature Extraction, 
Feature Engineering, or dropping one of the two correlated features.

5) Our label "Class" needs to be converted to a numerical feature for this 
classification task. Given we have 7 different categories, then our new 
features will be numerical values within the range (0-6).

6) ---------------------- Consider Binning Columns -------------------------
    
7) The data needs to be scaled for two reasons. First to enable us detect outliers.
Second, to allow us have all values within a given scale. ---> For this problem, 
we can consider using the Z-Score for Standardization or MinMax for Normalization.

8) Remove outliers in the dataset. We detected 3561 data points as outliers in 
the standard normal distribution. ---> Solve using data filtering. 
 
    
9) Since we didn't remove the rows that had outiers being that this would mean
we lose the entire information gotten from that data point, instead, we choose
to replace the outliers with np.nan and treat them as missing values we need 
to fix in our data. ---> For this, we consider various imputers. I have chosen 
to go with the Iterative Imputer from the sci-kit learn library.
    
    
    
NOTE: Some of these issues will be addressed later in the flow of the program.
"""
    # --- Solution:
# Bean ID as string not integer
dataset["Bean ID"] = dataset["Bean ID"].astype(str)

# Dropping Bean ID
dataset = dataset.drop("Bean ID", axis = 1)

# Encode the label "Class" for our ML operation.
encoder = LabelEncoder()
dataset["Class"] = encoder.fit_transform(dataset["Class"])

# Select dependent and independent variables
X = dataset.drop("Class", axis = 1)
y = dataset.Class

# Scaling the data ---> Standardization
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X, y), columns = scaler.get_feature_names_out())

# Check outliers
X = X[(X >= -3) & (X <= 3)]
count_outliers = X.isnull().sum().sum()

# Filling missing values
imputer = IterativeImputer(random_state = 0, sample_posterior = True, initial_strategy = "median")
X = imputer.fit_transform(X, y)





# QUESTION 2: Build a classifier for bean type (Class) with relevant features
    # --- Solution:
# Feature Extraction - Dimensionality Reduction using Linear Discriminant Analysis
lda_object = LinearDiscriminantAnalysis()
new_X = lda_object.fit_transform(X, y)
explained_variance_ratio = lda_object.explained_variance_ratio_

# Split the dataset into training and test set
# ---> Train Split 80%
# ---> Test Split 20%
X_train, X_test, y_train, y_test = train_test_split(new_X, y, test_size = 0.2, random_state = 0)

# Fixing unbalanced dataset
resampler = RandomOverSampler(random_state = 0)
resampler = SMOTE(random_state = 0)
X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)

# Model Building
classifiers = [LogisticRegression(random_state = 0, multi_class = "multinomial", solver = 'newton-cg'),
                GaussianNB(),
                RandomForestClassifier(random_state = 0),
                KNeighborsClassifier(),
                XGBClassifier(random_state = 0),
                SVC(kernel = 'linear')]

algorithm_metrics, cross_validation_metrics, model_info = build_multiple_classifiers(classifiers, 
                                                                                      X_resampled, 
                                                                                      y_resampled, 
                                                                                      X_test, 
                                                                                      y_test)
save_model = save_model_from_cross_validation(models_info = model_info, 
                                              algorithm = "LogisticRegression", 
                                              index = 5)
