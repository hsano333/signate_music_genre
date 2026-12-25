import sys
import os
from ensemble.stacking import Stacking
from datetime import datetime

# from models.mytorch.my_torch import MyTorch
from pathlib import Path
import yaml
from common.utility import Utility

# from models.xgboost.my_xgboost import MyXGBoost
# from models.lightgbm.my_light_gbm import MyLightGBM

# from models.randomforest.my_randomforest import MyRandomForest
# from models.knn.my_knn import MyKNearestNeighbors
# from models.svc.my_svc import MySupportVectorMachine
# from models.logistic_regression.my_logistic_regression import MyLogisticRegression
from dataset.src.processed_dataset import ProcessedDataset

# from dataset.src.time_dataset import TimeDataset
# from dataset.src.processed_dataset_xgboost import ProcessedDatasetXGBoost
# from dataset.src.processed_dataset_dummies import ProcessedDatasetDummies
from optimizer.my_optuna import MyOptuna

from common.my_enum import MLTask
import pandas as pd
import copy
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np
import torch

# ConfigFileName = "config.yaml"
# config_path = Path(__file__).parent.resolve() / "common" / ConfigFileName
config = Utility().load_yaml_config()


def stacking_cv(ensemble, train_models, predict_model, outer_evaluation, task):
    (train_path, _) = train_models[0][1].get_path()
    dataset_name = train_models[0][1].get_name()
    train_pd = pd.read_csv(train_path)

    kf = Utility().get_kf(task, 5, 42)
    target_feature = config["base_target"]["target_feature"]
    train_y = train_pd[target_feature]
    # train_x = train_pd.drop([target_feature], axis=1)
    train_x = train_pd

    current_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    train_cv_path = os.path.join(current_dir, "data", f"stacking_{dataset_name}_cv")

    if os.path.exists(train_cv_path) is False:
        os.makedirs(train_cv_path)

        for i, (tr_idx, val_idx) in enumerate(kf.split(train_x, train_y), start=1):
            tmp_train_cv_path = os.path.join(train_cv_path, f"train_cv{str(i)}.csv")
            tmp_val_cv_path = os.path.join(train_cv_path, f"val_cv{str(i)}.csv")

            train_data = train_x.iloc[tr_idx]
            val_data = train_x.iloc[val_idx]
            val_data = val_data.drop([target_feature], axis=1)

            train_data.to_csv(tmp_train_cv_path, header=True, index=False)
            val_data.to_csv(tmp_val_cv_path, header=True, index=False)

    frac = 1

    result = []
    for i, (tr_idx, val_idx) in enumerate(kf.split(train_x, train_y), start=1):
        for name, dataset, model, evaluation in train_models:
            # for i, (tr_idx, val_idx) in enumerate(kf.split(train_x, train_y), start=1):
            tmp_train_cv_path = os.path.join(train_cv_path, f"train_cv{str(i)}.csv")
            train_data = pd.read_csv(tmp_train_cv_path)
            tmp_val_cv_path = os.path.join(train_cv_path, f"val_cv{str(i)}.csv")
            test_data = pd.read_csv(tmp_val_cv_path)
            dataset.set_name(f"{name}_cv{i}")
            dataset.load(frac, overwrite=False, train=train_data, test=test_data)

        train(ensemble, train_models)
        tmp_result = predict(
            ensemble, train_models, predict_model, outer_evaluation, None
        )
        # print(f"{tmp_result[0:30]=}")
        # print(f"{tmp_result[-50:-20]=}")
        # test_data = tmp_result.get_numpy_data()[2]
        result.append(tmp_result)

    pass
    print(f"{result=}")


def validation(
    ensemble, train_models, predict_model, evaluation, task=MLTask.Classification
):
    # if len(train_models) > 1:
    #     stacking_cv(ensemble, train_models, predict_model, evaluation, task)
    #     return

    for model in train_models:
        ensemble.clear_models()
        ensemble.add_model(*model)
        params = {"force_make": True}
        ensemble.learn(0, params)

    ensemble.print_scores()
    return


def optimize(models, task=MLTask.Classification):
    optimizer = MyOptuna(config, task)
    for model in models:
        optimizer.add_model(*model)
    optimizer.optimize_models(task, True)


def optimize_predict(ensemble, train_models, predict_model, task, other_models):
    for model in train_models:
        ensemble.add_model(*model)

    tmp_dataset = train_models[0][1]
    raw_label = tmp_dataset.get_raw_label()
    trend, seasonal, future = tmp_dataset.get_timedata()
    print(f"{seasonal=}")

    print(f"{trend.shape=}, {seasonal.shape=},{future.shape=}")
    print(f"{trend.iloc[1]=}, {seasonal.iloc[1]=},{future.iloc[1]=}")

    result_dataset = ensemble.make_features(forece_make=False)
    result_dataset.set_raw_label(raw_label)
    # result_dataset.transform_label()

    optimizer = MyOptuna(config, task)
    predict_model[1] = result_dataset
    optimizer.add_model(*predict_model)
    optimizer.optimize_models(task, True)

    ensemble.clear_models()
    predict_model[1] = result_dataset
    ensemble.add_model(*predict_model)
    result_dataset = ensemble.make_features(forece_make=False)


def train(ensemble, models):
    # ensemble = Stacking(config, MLTask.Classification)
    for model in models:
        ensemble.add_model(*model)
    params = {"forece_make": True}
    ensemble.learn(0, params)
    # result_dataset = ensemble.make_features(forece_make=True)


def predict(ensemble, train_models, predict_model, evaluation, other_models):
    for model in train_models:
        ensemble.add_model(*model)

    dataset = train_models[0][1]
    first_day = dataset.get_base_day()
    print(f"{first_day=}, {first_day.weekday()=}")
    submit_first_day = datetime.strptime("2016-04-01", "%Y-%m-%d").date()
    print(f"{submit_first_day=}, {submit_first_day.weekday()=}")
    diff_weekday = 7 - ((7 + (first_day.weekday() - submit_first_day.weekday())) % 7)

    week_offset = dataset.get_week_min_value()

    zero_flag = dataset.get_zero_flag()

    trend, seasonal, week_seasonal = dataset.get_timedata()
    future_model = dataset.get_time_model()
    # test_time_id = dataset.get_time_model()
    # print(f"{trend.shape=}, {seasonal.shape=}")
    # print(f"{trend.iloc[1]=}, {seasonal.iloc[1]=}")

    # raw_label_data = dataset.get_raw_label()
    raw_label_data = dataset.get_numpy_data()[1]
    test_data = dataset.get_numpy_data()[2]

    result_dataset = ensemble.make_features(forece_make=False)
    result_dataset.set_raw_label(dataset.get_raw_label())

    ensemble.clear_models()
    predict_model[1] = result_dataset
    ensemble.add_model(*predict_model)

    final_result = ensemble.forecast_and_get_data()
    pred_data = final_result.get_numpy_data()[0]
    label = final_result.get_numpy_data()[1]

    # print(f"{pred_data[0:30]=}")
    # print(f"{pred_data[-70:-40]=}")

    # print(f"{raw_label_data.shape=}, {pred_data.shape=}")
    train_score = evaluation(raw_label_data, pred_data)
    # train_score = evaluation(raw_label_data, pred_data)
    print(f"Result Train Result Score: {train_score:.4f}")

    test_data = (
        final_result.get_numpy_data()[2]
        # + test_offset.to_frame().to_numpy()
    )
    # print(f"{test_data=}")
    # print(f"{type(test_data)=}")
    # print(f"{test_data=}")

    id, submit_id = dataset.get_submit_id()
    # print(f"{id[0:10]=}")
    # print(f"{id.shape=}")
    # tmp_time = pd.DataFrame({"timedate": id})
    new_trend = future_model.predict(id)
    # print(f"{new_trend.shape=}")
    # print(f"{test_data.shape=}")
    # print(f"{seasonal[-365:].shape=}")

    # 730は2014/4/1, 1095は2015/4/1. うるう年を考慮したくないので、2014/4/1から開始する
    submit_data = np.expm1(test_data + (new_trend + seasonal[730:1095]))

    submit_data = np.asarray(submit_data) + np.asarray(
        week_seasonal[diff_weekday : 365 + diff_weekday]
    )
    submit_data = submit_data - week_offset[0]

    print(f"{zero_flag=}")

    df = pd.DataFrame({"timedate": submit_id.to_numpy(), "data": submit_data})
    print(f"{df=}")
    df.loc[zero_flag, "data"] = 0
    # df = pd.DataFrame({"id": id, "activity": np.argmax(test_data, axis=1).astype(int)})
    df.to_csv("submission.csv", index=False, header=False, sep=",")
    return submit_data

    # df2 = pd.DataFrame({"activity": pred_data.reshape(-1)})
    # df2.to_csv("submission_pred.tsv", index=False, header=False, sep="\t")
