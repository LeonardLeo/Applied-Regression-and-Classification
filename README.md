# Applied Regression and Classification

Comparative modelling of house prices and dry-bean varieties. The dedicated [UK house-price analysis](https://github.com/LeonardLeo/Creating-a-Predictive-Model-and-Analyzing-the-Impact-of-Brexit-on-UK-House-Prices) maintains the regression investigation.

## Dry-bean classification

The maintained classification experiment uses the independently sourced public Dry Bean dataset by Koklu and Ozkan (2020), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset), DOI [10.24432/C50S4B](https://doi.org/10.24432/C50S4B), CC BY 4.0. It contains 13,611 records, 16 geometric descriptors and seven bean varieties. This public snapshot is a separately attributed input, rather than a claim that an earlier missing workbook was recovered.

Exact feature duplicates and conflicting labels are checked before splitting. A stratified 75/25 partition reserves the test set; three-fold training-only cross-validation compares a majority baseline, scaled logistic regression, random forest and histogram gradient boosting by macro F1. All test reports include class-level precision, recall and F1. These are fixed model comparisons on one dataset and do not establish performance on new imaging equipment or bean populations.

## Reproduce

```bash
pip install -r requirements-analysis.txt
python -m unittest -v test_bean_analysis
python download_beans.py
python bean_analysis.py
```

The workflow produces classification reports, input fingerprint and analytical charts. The source files are retained in their original locations.
