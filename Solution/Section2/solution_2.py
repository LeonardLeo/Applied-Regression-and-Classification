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
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from solution2_functions import (eda,
                                 build_multiple_classifiers,
                                 save_model_from_cross_validation)
import joblib

# Get the dataset
dataset = pd.read_excel("../../Datasets/Coursework Datasets/Dry_Beans_Data.xlsx")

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
    
6) The data needs to be scaled to allow our models train properly on the data. 
---> For this problem, we can consider using the Z-Score for Standardization or 
MinMax for Normalization.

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

# Split the dataset into training and test set
# ---> Train Split 80%
# ---> Test Split 20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

# Feature Extraction - Dimensionality Reduction using Linear Discriminant Analysis
lda_object = LinearDiscriminantAnalysis()
X_train = lda_object.fit_transform(X_train, y_train)
X_test = lda_object.transform(X_test)
explained_variance_ratio = lda_object.explained_variance_ratio_

# Exploratory data analysis after data processing
data_eda = eda(dataset, graphs = False)

# Scaling the data ---> Standardization
X_scaler = StandardScaler()
X_train = pd.DataFrame(X_scaler.fit_transform(X_train))
X_test = pd.DataFrame(X_scaler.transform(X_test))

# Fixing unbalanced dataset
resampler = RandomOverSampler(random_state = 0)
resampler = SMOTE(random_state = 0)
X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)





# QUESTION 2: Build a classifier for bean type (Class) with relevant features
    # --- Solution:
# Model Building
classifiers = [LogisticRegression(random_state = 0, multi_class = "multinomial", solver = 'newton-cg'),
                GaussianNB(),
                KNeighborsClassifier()]

algorithm_metrics, cross_validation_metrics, model_info = build_multiple_classifiers(classifiers, 
                                                                                      X_resampled, 
                                                                                      y_resampled, 
                                                                                      X_test,
                                                                                      y_test)
       
average_fit_time = cross_validation_metrics["Fit time"].mean()     
average_score_time = cross_validation_metrics["Score time"].mean()  
              
joblib.dump(model_info, "model_info")

"""
CONCLUSIONS

The initial algorithms used to train on the dataset are:
    - Logistic Regression
    - Gaussian Naive Bayes
    - KNN Classifier
These algorithms are evaluated using the following metrics:
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - Cross Validation Mean
    - Cross Validation Standard Deviation
    - Highest Test Score from Cross Validation
    - Fit Time
    - Score Time
    
What makes the group of models excellent for prediction is the speed of prediction with the Gaussian Naive Bayes able
to fit and score immediately(Zero seconds). This also goes for other algorithms here as they share some high level speed
in prediction.
* Fit time ---> Range (0 - 0.76)seconds
* Score time ---> Range (0 - 0.079)seconds
* Cross Validation test score ---> Range (92% - 96%)

Accross all evaluation metrics in prediction, accuracy, precision, recall, f1 score, and cross validation mean, all 
algorithms performed above the 90th percentile in both training and testing, indicating how efficient these algorithms
are in predicting the different classes of beans.
"""

# Save your best classifier if any
save_model = save_model_from_cross_validation(models_info = model_info, 
                                              algorithm = "KNeighborsClassifier", 
                                              index = 9)



# QUESTION 3: Investigate further by using ensemble methods
    # --- Solution:
# Model Building
ensemble_classifiers = [RandomForestClassifier(random_state = 0), XGBClassifier(random_state = 0)]

ensemble_algorithm_metrics, ensemble_cross_val_metrics, ensemble_model_info = build_multiple_classifiers(ensemble_classifiers, 
                                                                                      X_resampled, 
                                                                                      y_resampled, 
                                                                                      X_test, 
                                                                                      y_test)

average_ensemble_fit_time = ensemble_cross_val_metrics["Fit time"].mean()     
average_ensemble_score_time = ensemble_cross_val_metrics["Score time"].mean()  
                                                                         
joblib.dump(ensemble_model_info, "ensemble_model_info")

"""
FINDINGS - How it compares to (Q2b)

The ensemble algorithms used to train on the dataset are:
    - Random Forest Classifier
    - Extreme Gradient Boosting Classifier (xgboost)
These algorithms are evaluated using the following metrics:
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - Cross Validation Mean
    - Cross Validation Standard Deviation
    - Highest Test Score from Cross Validation
    - Fit Time
    - Score Time

The ensemble algorithms outperform the single algorithms in terms of precision, 
recall, and f1 score during model training with the RandomForestClassifier achieving a
100% accuracy. However, we see that the single algorithms out perform the ensemble algorithms 
while testing with the Logistic Regression recording the highest values of above 92% across the
accuracy, precision, recall, and f1 score. It's worth nothing that the differences in the single 
and ensemble algorithms while testing is not significant with both ensemble algorithms registering 
91% across all accuracy, precision, recall, and f1 score.

The ensemble algorithms have the best cross validation mean, both registering 95% while among the 
single algorithms, KNN Classifier ranked highest with 94%. The single algorithms have the better 
spread with the least cross validation standard deviation of 0.67 from the Gaussian Naive Bayes. 
Both ensemble algorithms have similar spread of around 1.16.

The algorithm with the lowest fit time and score time is the single algorithms, Gaussian Naive Bayes,
making it the fastest algorithm. All other single algorithms have relativly low fit time and score time
with the maximum fit time registered at 0.76 seconds with the Logistic Regression and the maximum score time of
0.079 seconds with the KNN classifier. When we compare these numbers with the ensemble algorithms, we see the 
ensemble algorithms take longer to fit and score. The Extreme Gradient Boosting Classifier has the longest fit 
time of 10.8 seconds. The least fit time recorded is approximately 4 seconds with the Random Forest Classifier.
The ensemble algorithm has a maximum score time of 0.1 seconds and a minimum of approximately 0.02 seconds with 
the Random Forest Classifier and Extreme Gradient Boosting Classifier respectively.

The highest test score achieved from cross validation comes from the ensemble algorithm with a score of 97% with
the Random Forest Classifier. We also observe that the ensemble algorithms generally did very excellently with test
scores between 93.5% and 97%, while the single algorithms test scores range from 91% to 96%.

In conclusion, it is clear that the ensemble algorithms boost the predictive capacity on our dataset and makes it more
robust in predicting the various classes. The choice of the best model will have been easy to select if we just focus 
on predictive capacity, it will be the ensemble Random Forest Classifier. However, taken speed of the models processing
into account, then the single algorithm KNN Classifier will be the best model.

"""

# Save your best classifier if any
save_model = save_model_from_cross_validation(models_info = ensemble_model_info, 
                                              algorithm = "RandomForestClassifier", 
                                              index = 9)
