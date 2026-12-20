from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def compare():
    x, diagnosis = load_breast_cancer(return_X_y=True)
    malignant = (diagnosis == 0).astype(int)
    train, test, y, truth = train_test_split(
        x, malignant, test_size=0.2, stratify=malignant, random_state=42
    )
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "RBF SVM": make_pipeline(StandardScaler(), SVC())
    }
    scores = {}
    for name, model in models.items():
        folds = cross_val_score(model, train, y, cv=5, scoring="roc_auc")
        scores[name] = folds.mean()
        print(f"{name}: mean validation AUC {folds.mean():.5f}, SD {folds.std():.5f}")

    # Compare on the training folds before opening the test set.
    winner = max(scores, key=scores.get)
    model = models[winner].fit(train, y)
    pred = model.predict(test)
    print(winner, "test AUC", round(roc_auc_score(truth, model.decision_function(test)), 4))
    print(confusion_matrix(truth, pred))
    print(classification_report(truth, pred, target_names=["benign", "malignant"], digits=4))


if __name__ == "__main__":
    compare()
