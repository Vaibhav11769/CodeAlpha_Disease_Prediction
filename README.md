# Classifying breast tumor samples

Logistic regression missed 3 of the 42 malignant samples in the test set. It also classified one benign sample as malignant.

| Actual diagnosis | Predicted benign | Predicted malignant |
|---|---:|---:|
| Benign | 71 | 1 |
| Malignant | 3 | 39 |

The [Wisconsin Diagnostic dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) contains 30 measurements of cell nuclei from each of 569 samples. The question here is whether those measurements distinguish the two diagnoses. This experiment cannot predict a person's future cancer risk.

## Model comparison

The stratified split reserved 114 samples for testing. Each of five training folds used its own scaler. Mean validation ROC AUC was 0.99515 for logistic regression and 0.99422 for an RBF support vector machine. The difference was smaller than the variation across folds, so there's little evidence for a clear winner.

Logistic regression had the higher mean and went on to the test set. Accuracy was 96.49%, malignant recall was 92.86% and ROC AUC was 0.996. These results come from one dataset and have no clinical validation.

## Reproduce

```sh
python -m pip install -r requirements.txt
python tumors.py
```

Scikit-learn includes the data. The script prints both validation scores and the test classification report.
