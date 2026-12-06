import os
import sys
import dill
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV

from src.exception import CustomException


def save_object(file_path, obj):
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys)

def evaluate_models(X_train, y_train, X_test, y_test, models, params):
    try:
        report = {}
        fitted_models = {}

        for name, model in models.items():
            param_grid = params.get(name, {})

            gs = GridSearchCV(model, param_grid, cv=3, scoring="roc_auc", n_jobs=-1)
            gs.fit(X_train, y_train)

            best_model = gs.best_estimator_
            y_test_proba = best_model.predict_proba(X_test)[:, 1]
            report[name] = roc_auc_score(y_test, y_test_proba)
            fitted_models[name] = best_model

        return report, fitted_models

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)