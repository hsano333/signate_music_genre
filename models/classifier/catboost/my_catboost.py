import os
import importlib
import pandas as pd
import sys
from models.abstract_model import IModel
from pathlib import Path
import torch._dynamo
import time
import datetime
import numpy as np
import joblib
import copy
import random

from catboost import CatBoostClassifier
from catboost import Pool
from sklearn import datasets, preprocessing
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score
from numpy import argmax
from common.utility import Utility

BATCH_SIZE = 40
EPOCH_SIZE = 100
NUM_WORKERS = 4


class MyCatBoost(IModel):
    def __init__(
        self,
        config,
        save_dir,
        train=None,
        val=None,
        test=None,
        evaluation=None,
        optuna_trial=None,
    ):
        self.model = None
        self.config = config
        self.train_dataset = train
        self.val_dataset = val
        self.test_dataset = test
        self.evaluation = evaluation
        self.save_dir = save_dir
        if save_dir is None:
            self.save_dir = Path(__file__).resolve().parent
        self.save_model_path = os.path.join(
            self.save_dir, self.config["model_file_name"]
        )
        self.is_optimize = self.config.get("is_optimize", False)
        self.n_estimators = 150
        self.proba = config.get("proba", True)

        self.old_score = 0.0
        self.max_direction = True
        if config.get("optimize_direction", False) == "minimize":
            self.max_direction = False
            self.old_score = 100000.0

        if os.path.isdir(self.save_dir) is False:
            os.makedirs(self.save_dir)
        elif self.is_optimize:
            pass
        elif self.config["overwrite"] is True:
            if os.path.isfile(self.save_model_path):
                os.remove(self.save_model_path)
        elif os.path.isfile(self.save_model_path):
            loaded_data = joblib.load(self.save_model_path)
            self.model = loaded_data["model"]
            self.old_score = loaded_data["score"]

    @classmethod
    def get_name(self):
        current_dir = Path(__file__).resolve().parent.name
        return current_dir

    def learn(self, i, params=None):
        (train_data, train_label, _) = self.train_dataset.get_numpy_data()
        (val_data, val_label, _) = self.val_dataset.get_numpy_data()

        cat_train = Pool(train_data, train_label)
        cat_val = Pool(val_data, val_label)
        cat_test = Pool(val_data)

        if self.model is not None:
            pred = self.model.predict(val_data)
            pred_proba = self.model.predict_proba(val_data)
            # y_pred = pred.argmax(axis=1)
            score = self.evaluation(val_label, pred)
            print("CatBoost Model already exists. Skipping training.")
            print(f"Validation Score: {score:.4f}")
            return

        print(f"{params=}")
        self.model = CatBoostClassifier(**params, verbose=100)
        self.model.fit(cat_train, eval_set=cat_val, early_stopping_rounds=100)
        pred_proba = self.model.predict_proba(cat_test)
        pred = self.model.predict(cat_test)

        # 最適化のときはここで終了
        if self.is_optimize:
            return

        # y_pred = pred.argmax(axis=1)

        # print(f"{pred=}")
        # print(f"{val_label=}")

        score = self.evaluation(val_label, pred)
        print(f"CatBoost Score: {score:.4f}")

        if (score > self.old_score and self.max_direction) or (
            score <= self.old_score and self.max_direction is False
        ):
            data_to_save = {
                "model": self.model,
                "score": score,
            }
            # モデルを保存
            joblib.dump(data_to_save, self.save_model_path)
            print(f"Model saved to {self.save_model_path}")
        else:
            print(
                f"Old Model Score:{self.old_score:.4f}\n No improvement in Score. Model not saved."
            )

    def reload(self):
        pass

    def forecast(self, data):
        cat_forecast = Pool(data.numpy())
        predictions = self.model.predict_proba(cat_forecast)
        return torch.tensor(predictions.astype(np.float32))

    def get_model_params(self, trial, model_config):
        params = Utility().get_model_params(trial, model_config)
        if params["grow_policy"] == "Depthwise" or params["grow_policy"] == "Lossguide":
            params["boosting_type"] = "Plain"
        if params["loss_function"] == "MAE":
            if params["leaf_estimation_method"] == "Newton":
                if random.random() >= 0.5:
                    params["leaf_estimation_method"] = "Gradient"
                else:
                    params["leaf_estimation_method"] = "Exact"
        if params["bootstrap_type"] != "Bayesian":
            del params["bagging_temperature"]
        # histの計算をCUDA(GPU)で行うが、実際やるとCPUより遅かった。
        # データサイズが小さいのが原因？
        # if params.get("tree_method") == "hist":
        #     params["device"] = "cuda"
        return params

    def get_model_optimized_params(self, model_config):
        return model_config.get("learned_params", {})

    def check_params(self, params):
        pass

    def clear(self):
        pass
