import my_ml
import sys
import numpy as np
from ensemble.stacking import Stacking
from ensemble.blending import Blending
from pathlib import Path
import yaml
import torch
from common.utility import Utility

from dataset.src.processed_dataset import ProcessedDataset
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import LinearRegression


# 回帰
# from models.regression.mytorch.my_torch import MyTorch
# from models.regression.xgboost.my_xgboost import MyXGBoost
# from models.regression.catboost.my_catboost import MyCatBoost
# from models.regression.lightgbm.my_light_gbm import MyLightGBM
# from models.regression.randomforest.my_randomforest import MyRandomForest
# from models.regression.knn.my_knn import MyKNearestNeighbors
# from models.regression.svm.my_svm import MySupportVectorMachine
# from models.regression.ransac.my_ransac import MyRANSAC
# from models.regression.polynomial.my_polynomial import MyPolynomial
from models.regression.linear_regression.my_linear_regression import MyLinearRegression
from models.regression.ridge_regression.my_ridge_regression import MyRidgeRegression

# 分類
from models.classification.mytorch.my_torch import MyTorch
from models.classification.xgboost.my_xgboost import MyXGBoost
from models.classification.catboost.my_catboost import MyCatBoost
from models.classification.lightgbm.my_light_gbm import MyLightGBM
from models.classification.randomforest.my_randomforest import MyRandomForest
from models.classification.knn.my_knn import MyKNearestNeighbors
from models.classification.svm.my_svm import MySupportVectorMachine
from models.classification.ransac.my_ransac import MyRANSAC
from models.classification.polynomial.my_polynomial import MyPolynomial
from models.classification.logistic_regression.my_logistic_regression import (
    MyLogisticRegression,
)


# import sklearn.metrics.accuracy_score
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    log_loss,
    mean_absolute_error,
)


# from dataset.src.processed_dataset_dummies import ProcessedDatasetDummies
from optimizer.my_optuna import MyOptuna

from common.my_enum import MLTask
import pandas as pd
import copy

args = sys.argv
config = Utility().load_yaml_config()
task = MLTask.Regression
# BaseEvaluation = root_mean_squared_error
# BaseEvaluation = accuracy_score


def my_evaluation(y_true, y_pred):
    print("My Evaluation")
    # print(f"{y_true.shape=}, {y_pred.shape=}")
    # print(f"{y_true[0:15]=}, {y_pred[0:15]=}")
    # print(f"{np.argmax(y_pred, axis=1)[0:15]=}, {y_true[0:15]=}")
    # for classifier
    # return mean_absolute_error(y_true, np.argmax(y_pred, axis=1))
    # for regressor
    # return mean_absolute_error(y_true, y_pred)
    print(f"{y_true.shape=}, {y_pred.shape=}")
    if y_pred.ndim > 1:
        y_pred = np.argmax(y_pred, axis=1)
    score = f1_score(y_true, y_pred, average="macro")
    print(f"{score=}")
    # return f1_score(y_true, y_pred, average="macro")
    return accuracy_score(y_true, y_pred)


def my_last_evaluation(y_true, y_pred):
    print("Last Evaluation")
    # print(f"{y_true.shape=}, {y_pred.shape=}")
    # print(f"{y_true[0:15]=}, {y_pred[0:15]=}")
    # y_pred_class = np.round(y_pred).astype(int)
    if y_pred.ndim == 1:
        return accuracy_score(y_true, y_pred.astype(np.float32))
    else:
        return accuracy_score(y_true, np.argmax(y_pred, axis=1))


BaseEvaluation = my_evaluation
LastEvaluation = my_last_evaluation


def make_models():
    dataset = ProcessedDataset(config["original_dataset"], "apple")
    dataset.load()

    my_torch = MyTorch
    mytorch = ["mytorch", dataset, my_torch, BaseEvaluation]
    randomforest = ["randomforest_regressor", dataset, MyRandomForest, BaseEvaluation]
    light_gbm = ["lightgbm_classifier", dataset, MyLightGBM, BaseEvaluation]
    xgboost = ["xgboost_regressor", dataset, MyXGBoost, BaseEvaluation]
    catboost = ["catboost_regressor", dataset, MyCatBoost, BaseEvaluation]
    logistic_regression = [
        "logistic_regression",
        dataset,
        MyLogisticRegression,
        BaseEvaluation,
    ]
    svm = ["svr", dataset, MySupportVectorMachine, BaseEvaluation]

    models = {
        "mytorch": mytorch,
        "randomforest": randomforest,
        "lightgbm": light_gbm,
        "xgboost": xgboost,
        "catboost": catboost,
        "svm": svm,
        "logistic_regression": logistic_regression,
        # "ridge_meta": ridge_meta,
        # "knn": knn,
        # "svc": svc,
        # "poly": poly,
        # "time_xgboost": time_xgboost,
        # "time_linear_regression": time_model,
    }

    return models


def make_predict_models():
    logistic_regression = [
        "result_logistic_regression",
        None,
        MyLogisticRegression,
        LastEvaluation,
    ]
    xgboost = ["result_xgboost", None, MyXGBoost, LastEvaluation]
    linear_regression = [
        "result_linear_regression",
        None,
        MyLinearRegression,
        LastEvaluation,
    ]

    ridge_meta = [
        "result_ridge_regression",
        None,
        MyRidgeRegression,
        BaseEvaluation,
    ]

    models = {
        "xgboost": xgboost,
        "logistic_regression": logistic_regression,
        "linear_regression": linear_regression,
        "ridge_meta": ridge_meta,
    }
    return models


def get_train_models(models):
    selected_models = []
    names = [
        # "mytorch",
        # # # # "svm",
        # "randomforest",
        # "xgboost",
        # "catboost",
        "lightgbm",
        # "knn",
        # "ransac",
        # "poly",
        # "time_xgboost",
        # "logistic_regression",
        # "svc",
        # "time_linear_regression",
    ]
    for name in names:
        selected_models.append(models[name])
    return selected_models


def get_predict_model(models):
    selected_model = models["ridge_meta"]
    # selected_model = models["logistic_regression"]
    # selected_model = models["xgboost"]
    # selected_model = models["linear_regression"]
    return selected_model


# その他必要なモデルをpredictに使用する場合に指定
# def get_other_models(models):
#     selected_models = []
#     selected_models.append(models["poly"])
#     return selected_models


def main():
    all_models = make_models()
    predict_models = make_predict_models()
    train_models = get_train_models(all_models)
    predict_model = get_predict_model(predict_models)
    # other_models = get_other_models(all_models)

    ensemble = Stacking(config, BaseEvaluation, task)
    # time_models = all_models["time_xgboost"]
    # ensemble = Blending(config, MLTask.Classification, False)

    if args[1] == "validation":
        my_ml.validation(ensemble, train_models, predict_model, BaseEvaluation, task)
    elif args[1] == "stacking_cv":
        my_ml.stacking_cv(ensemble, train_models, predict_model, BaseEvaluation, task)
    elif args[1] == "optimize":
        my_ml.optimize(train_models, task)
    elif args[1] == "train":
        my_ml.train(ensemble, train_models)
    elif args[1] == "optimize_predict":
        my_ml.optimize_predict(ensemble, train_models, predict_model, task, None)
    elif args[1] == "predict":
        my_ml.predict(ensemble, train_models, predict_model, LastEvaluation, None)
    else:
        print(
            "Invalid argument. Use 'validation', 'stacking_cv', 'optimize', 'optimize_predict', 'train', or 'predict'."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
