# Scripting for Data Analysis – Coursework 2

Two applied modelling exercises from the MSc Applied Data Science programme, University of Buckingham (2024). The first studies UK house prices during the Brexit transition; the second compares classifiers for identifying dry-bean varieties.

## Section 1: UK house-price analysis

The [original notebook](Solution/Section1/Section1_Solution_Notebook.ipynb), modelling scripts and graphs document exploratory analysis and a comparison of linear, ridge, lasso, nearest-neighbour and stochastic-gradient regression models. This work already has a dedicated portfolio repository: [Brexit and UK House Prices](https://github.com/LeonardLeo/Creating-a-Predictive-Model-and-Analyzing-the-Impact-of-Brexit-on-UK-House-Prices). The submitted files stay here as an archive.

## Section 2: Dry-bean classification

The [classification script](Solution/Section2/solution_2.py) examines bean measurements and predicts the class of each bean. It encodes class labels, removes the bean identifier, separates training and test data, explores linear discriminant analysis and standardisation, and compares Gaussian naive Bayes, logistic regression, nearest neighbours, random forests and XGBoost. The original investigation also considers oversampling and ensemble methods.

![Original classification comparison output](Solution/Section2/outputs/algorithm%20metrics.PNG)

## Reproducibility

The source script refers to `Datasets/Coursework Datasets/Dry_Beans_Data.xlsx`, which is not present in the tracked repository tree. The original screenshots and saved classifiers are retained but do not establish reproducibility on their own. A new run needs the authorised source workbook or a separately attributed public replacement. Any new classifier should fit preprocessing and resampling inside training folds to avoid leakage and report macro F1 alongside per-class metrics. Do not load untrusted saved model files.

## Repository structure

- `Solution/Section1/`: house-price notebook, Python code, model files and graphs.
- `Solution/Section2/`: bean classification code, helper functions, model files and evaluation screenshots.

This repository preserves the coursework; the standalone house-price project is not duplicated.
