import os
import sys
from dataclasses import dataclass

from catboost import CatBoostClassifier
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import evaluate_models, save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")
    threshold: float = 0.30


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting train and test arrays into features and target")
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Random Forest": RandomForestClassifier(random_state=42),
                "Gradient Boosting": GradientBoostingClassifier(random_state=42),
                "AdaBoost": AdaBoostClassifier(random_state=42),
                "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
                "CatBoost": CatBoostClassifier(random_state=42, verbose=False),
            }

            params = {
                "Logistic Regression": {"C": [0.1, 1, 10]},
                "Random Forest": {"n_estimators": [100, 200], "max_depth": [None, 10]},
                "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
                                      "max_depth": [3, 4]},
                "AdaBoost": {"n_estimators": [50, 100], "learning_rate": [0.5, 1.0]},
                "XGBoost": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
                            "max_depth": [3, 5]},
                "CatBoost": {"iterations": [200, 500], "depth": [4, 6]},
            }

            model_report, fitted_models = evaluate_models(
                X_train, y_train, X_test, y_test, models, params
            )
            for name, score in model_report.items():
                logging.info(f"{name}: ROC-AUC = {score:.3f}")

            best_model_name = max(model_report, key=model_report.get)
            best_model_score = model_report[best_model_name]
            best_model = fitted_models[best_model_name]

            if best_model_score < 0.75:
                raise CustomException("No model reached ROC-AUC of 0.75", sys)

            logging.info(f"Best model: {best_model_name} (ROC-AUC = {best_model_score:.3f})")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

            threshold = self.model_trainer_config.threshold
            y_pred = (best_model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
            logging.info(
                f"At threshold {threshold}: "
                f"precision = {precision_score(y_test, y_pred):.3f}, "
                f"recall = {recall_score(y_test, y_pred):.3f}, "
                f"F1 = {f1_score(y_test, y_pred):.3f}"
            )

            return best_model_name, best_model_score

        except Exception as e:
            raise CustomException(e, sys)