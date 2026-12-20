from torch.utils.data import Dataset
from sklearn import preprocessing
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from dataset.src.simple_dataset import SimpleDataset
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.seasonal import STL

# from sklearn.linear_model import LinearRegression as LR
from sklearn.linear_model import Ridge as LR
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from pathlib import Path
from datetime import datetime


from audiomentations import (
    Compose,
    AddGaussianNoise,
    TimeStretch,
    Shift,
    PitchShift,
    Gain,
    ApplyImpulseResponse,
)
import glob
from natsort import natsorted
import librosa
from sklearn.decomposition import PCA
import numpy as np

# import torchaudio
# from torchaudio import transforms as T
import torch
import random


# from sklearn.preprocessing import Normalizer


from common.my_enum import MLTask

# from models.linear_regression.my_linear_regression import MyLinearRegression
from dataset.src.time_dataset import TimeDataset

import joblib

import pandas as pd
import os
import cv2
from torchvision import transforms


class ProcessedDataset(Dataset):
    def __init__(self, config, name="processed_dataset"):
        current_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../")
        # 2012/4/1 Sunday 2016/4/1 friday
        self.start_day = "2011-04-01"
        self.first_day = "2012-04-01"
        self.default_path = (
            Path(os.path.dirname(os.path.abspath(__file__)))
            / "../"
            / "data"
            / "original"
            / name
        )
        self.default_path.mkdir(exist_ok=True)

        self.TRAIN_PATH = os.path.join(current_dir, "data", "original", "train.csv")
        self.TEST_PATH = os.path.join(current_dir, "data", "original", "test.csv")

        self.TRAIN_IMAGE_PATH = os.path.join(current_dir, "data", "original", "train")
        self.TEST_IMAGE_PATH = os.path.join(current_dir, "data", "original", "test")

        self.PREPOCESSED_PATH = self.default_path / "dataset_preprocessed.pkl"
        # self.PREPOCESSED_PATH = os.path.join(
        #     current_dir, "data", "original", "dataset_preprocessed.pkl"
        # )

        self.dateset_name = name
        self.config = config

    def get_numpy_data(self):
        return (self.data, self.label, self.test)
        # return (self.data.numpy(), self.label.numpy(), self.test_data.numpy())

    def get_submit_id(self):
        return self.submit_id, self.original_test_id

    def get_timedata(self):
        return self.trend, self.seasonal, self.week_seasonal

    def get_time_model(self):
        return self.future

    # def get_label_index(self):
    #     return self.raw_label.index

    def set_raw_label(self, raw_label):
        # pandas
        self.raw_label = raw_label

    def get_raw_label(self):
        # pandas
        return self.raw_label

    def convert_np_to_torch(self, data):
        return torch.tensor(data.values.astype(np.float32))

    # def get_label_scaler(self):
    #     return self.label_scaler

    # def get_mean_df(self):
    #     return (self.train_mean, self.test_mean)

    # def convert_onehot_encoder(self, encoder, data, name):
    #     encoderd_data = encoder.transform(data[[name]])
    #     feature_names = encoder.get_feature_names_out([name])
    #     tmp_df = pd.DataFrame(encoderd_data, columns=feature_names)
    #     return pd.concat([data, tmp_df], axis=1)

    # def convert_oneshot(self, data, name):
    #     encoded_data = pd.get_dummies(
    #         data,
    #         columns=[
    #             name,
    #         ],
    #     )
    #     return encoded_data

    # def transform_label(self, task):
    #     if task == MLTask.Regression:
    #         self.label_number = self.label.shape[0]
    #         # print(f"{type(self.label)=}")
    #         # self.label = torch.from_numpy(self.label)
    #     else:
    #         unique = self.raw_label.unique()
    #         self.le = LabelEncoder()
    #         raw_np_label = self.le.fit_transform(self.label)
    #         self.label = torch.from_numpy(raw_np_label)
    #         self.label_number = unique.shape[0]

    # def make_date_id(self):
    #     start_date = "2013-11-18"
    #     end_date = "2014-12-01"
    #
    #     all_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    #     df = pd.DataFrame(all_dates, columns=["date"])
    #     df["datetime"] = pd.to_datetime(df["date"])
    #     df["weekday"] = df["datetime"].dt.day_name()
    #     # df["weekday_i"] = df["date"].dt.dayofweek
    #
    #     df = df.reset_index()
    #     df = df.rename(columns={"index": "id"})
    #     df["week_id"] = df["id"] // 7
    #     # print(f"{df["week_id"]=}")
    #     df = df.drop(columns=["id", "date"])
    #
    #     return df

    # def get_mean_y(self, data, onehot_encoder):
    #     def trimmed_mean(x):
    #         if len(x) >= 3:
    #             return x.sort_values().iloc[0:-2].mean()
    #         else:
    #             return x.mean()  # データ数が2以下なら普通に平均
    #
    #     mean_y = data.groupby("week_id")["y"].agg(trimmed_mean).reset_index()
    #     tmp_label = mean_y["y"]
    #
    #     tmp_data = mean_y["week_id"]
    #
    #     liner = LinearRegression()
    #     # print(f"{tmp_data.shape=}, {tmp_label.shape=}")
    #     self.model = liner.fit(np.array(tmp_data).reshape(-1, 1), tmp_label)
    #
    #     return self.model

    # def test_augmentation(self, data, test_dir):
    #     test_images = []
    #     return_images = []
    #
    #     transform_test = transforms.Compose(
    #         [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    #     )
    #
    #     file_names = data[0].tolist()
    #     kernel_2x2 = np.ones((2, 2), np.uint8)
    #
    #     # num_images = len(file_names) * 7
    #     # Earr = np.empty((len(file_names), 7, 1, 28, 28), dtype=np.float32)
    #     arr = np.empty((len(file_names), 1, 28, 28), dtype=np.float32)
    #     i = -1
    #
    #     for name in file_names:
    #         filepath = os.path.join(test_dir, name)
    #         load_image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    #
    #         image = transform_test(load_image.astype(dtype=np.uint8))
    #         i = i + 1
    #         j = 0
    #         arr[i] = image.numpy()
    #
    #     return arr

    # def train_test_augmentation(self, data, data_dir):
    #     train_images = []
    #
    #     transform_train = transforms.Compose(
    #         [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    #     )
    #     file_names = data["file_name"].tolist()
    #     file_names[0]
    #     kernel_2x2 = np.ones((2, 2), np.uint8)
    #
    #     # num_images = len(file_names) * 10
    #     arr = np.empty((len(file_names), 1, 28, 28), dtype=np.float32)
    #     i = -1
    #     for name in file_names:
    #         filepath = os.path.join(data_dir, name)
    #         load_image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    #
    #         image = transform_train(load_image.astype(dtype=np.uint8))
    #         i = i + 1
    #         arr[i] = image.numpy()
    #
    #     return arr

    # def train_test_augmentation2(self, data, data_dir):
    #     train_images = []
    #
    #     transform_train = transforms.Compose(
    #         [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    #     )
    #     transform_augmentation = transforms.Compose(
    #         [
    #             transforms.ToTensor(),
    #             transforms.RandomRotation(15),
    #             transforms.RandomAffine(
    #                 degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)
    #             ),
    #             transforms.Normalize((0.5,), (0.5,)),
    #         ]
    #     )
    #
    #     file_names = data["file_name"].tolist()
    #     file_names[0]
    #     kernel_2x2 = np.ones((2, 2), np.uint8)
    #
    #     # num_images = len(file_names) * 10
    #     arr = np.empty((len(file_names), 1, 28, 28), dtype=np.float32)
    #     i = -1
    #     num_images = len(file_names) * 4
    #     arr = np.empty((num_images, 1, 28, 28), dtype=np.float32)
    #     for name in file_names:
    #         filepath = os.path.join(data_dir, name)
    #         load_image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    #
    #         image = transform_train(load_image.astype(dtype=np.uint8))
    #         i = i + 1
    #         arr[i] = image.numpy()
    #
    #         for k in range(3):
    #             image = transform_augmentation(load_image.astype(dtype=np.uint8))
    #             i = i + 1
    #             arr[i] = image.numpy()
    #
    #         # erode_image = cv2.erode(load_image, kernel_2x2, iterations=1)
    #         # for i in range(3):
    #         #     image = transform_augmentation(erode_image.astype(dtype=np.uint8))
    #         #     # train_images.append(image)
    #         #     i = i + 1
    #         #     arr[i] = image.numpy()
    #
    #     return arr
    #
    # def augmentation(self, data, data_dir):
    #     train_images = []
    #
    #     transform_train = transforms.Compose(
    #         [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    #     )
    #     transform_augmentation = transforms.Compose(
    #         [
    #             transforms.ToTensor(),
    #             transforms.RandomRotation(15),
    #             transforms.RandomAffine(
    #                 degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)
    #             ),
    #             transforms.Normalize((0.5,), (0.5,)),
    #         ]
    #     )
    #     file_names = data["file_name"].tolist()
    #     file_names[0]
    #     kernel_2x2 = np.ones((2, 2), np.uint8)
    #
    #     num_images = len(file_names) * 10
    #     arr = np.empty((num_images, 1, 28, 28), dtype=np.float32)
    #     i = -1
    #     for name in file_names:
    #         filepath = os.path.join(data_dir, name)
    #         load_image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    #
    #         image = transform_train(load_image.astype(dtype=np.uint8))
    #         i = i + 1
    #         arr[i] = image.numpy()
    #
    #         for m in range(3):
    #             image = transform_augmentation(load_image.astype(dtype=np.uint8))
    #             # train_images.append(image)
    #             i = i + 1
    #             arr[i] = image.numpy()
    #
    #         erode_image = cv2.erode(load_image, kernel_2x2, iterations=1)
    #         for m in range(3):
    #             image = transform_augmentation(erode_image.astype(dtype=np.uint8))
    #             # train_images.append(image)
    #             i = i + 1
    #             arr[i] = image.numpy()
    #
    #         dilate_image = cv2.dilate(load_image, kernel_2x2, iterations=1)
    #         for m in range(3):
    #             image = transform_augmentation(dilate_image.astype(dtype=np.uint8))
    #             # train_images.append(image)
    #             i = i + 1
    #             arr[i] = image.numpy()
    #
    #     return arr

    # def convert_mal2db(self, data, max_data, sr):
    #     if max_data < data.shape[1]:
    #         data = data[:, :max_data]
    #     elif max_data > data.shape[1]:
    #         data = torch.nn.functional.pad(data, (0, max_data - data.shape[1]))
    #     return librosa.power_to_db(data, ref=np.max)
    #     # return data

    # def get_mean_std(self, data_all):
    #     global_mean = data_all.mean(axis=(0, 2))
    #     global_std = data_all.std(axis=(0, 2))
    #     epsilon = 1e-7
    #     global_std_safe = global_std + epsilon
    #
    #     # ブロードキャストのために形状を (1, 96, 1) に拡張
    #     mean_broadcast = global_mean[:, np.newaxis]
    #     std_broadcast = global_std_safe[:, np.newaxis]
    #
    #     # 標準化の実行: (データ - 平均) / 標準偏差
    #     # NumPyが自動的に (96, 1) を (500, 96, 1305) にブロードキャストして計算します
    #     # standardized_data = (data_all - mean_broadcast) / std_broadcast
    #
    #     return mean_broadcast, std_broadcast

    def divide_date(self, df):
        # df["year"] = df["datetime"].dt.year
        df["month"] = df["datetime"].dt.month
        df["day_of_week"] = df["datetime"].dt.weekday
        df["week_of_month"] = np.select(
            [df["datetime"].dt.day <= 10, df["datetime"].dt.day <= 20],
            [0, 1],
            default=2,
        )

        # df["week_of_month"] = (
        #     (
        #         df["datetime"].dt.day
        #         - 1
        #         + df["datetime"].apply(lambda d: d.replace(day=1).weekday())
        #     )
        #     // 7
        # ) + 1
        return df

    def onehot(self, train, test):
        train = self.divide_date(train)
        test = self.divide_date(test)
        numeric_cols = [
            "prev_year_1",
            "prev_year_2",
            "prev_year_3",
        ]  # 標準化したい数値列
        categorical_cols = [
            "client",
            "close",
            "price_am",
            "price_pm",
            # "year",
            "month",
            "day_of_week",
            "week_of_month",
        ]  # One-Hotエンコーディングしたいラベル列
        my_scaler = StandardScaler()

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric_cols),
                (
                    "cat",
                    OneHotEncoder(
                        drop="first", sparse_output=False, handle_unknown="ignore"
                    ),
                    categorical_cols,
                ),
            ],
            remainder="passthrough",  # 指定しなかった列がある場合の処理（今回は全指定なので影響なし）
        )

        # 4. 変換の実行（numpyの配列として出力される）
        # tmp_train = train[train["datetime"] >= "22012-04-01"]
        tmp_train = train
        print(f"{tmp_train.columns=}")
        onehot_columns = [
            "client",
            "close",
            "price_am",
            "price_pm",
            # "year",
            "month",
            "day_of_week",
            "week_of_month",
        ]

        # tmp_train = tmp_train[onehot_columns]
        select_columns = onehot_columns + numeric_cols

        df_concat = pd.concat(
            [tmp_train[select_columns], test[select_columns]], axis=0, ignore_index=True
        )
        print(f"{df_concat.shape=}")
        print(f"{df_concat.columns=}")
        preprocessor.fit(df_concat)
        print(f"{tmp_train.shape=}")
        print(f"{test.shape=}")
        transformed_train = preprocessor.transform(tmp_train)
        transformed_test = preprocessor.transform(test)
        print(f"{transformed_train.shape=}")
        print(f"{transformed_test.shape=}")

        # my_scaler.fit(train[["y"]])

        # 5. 列名を取得して元の見やすいDataFrameに戻す
        feature_names = preprocessor.get_feature_names_out()
        transformed_train = pd.DataFrame(transformed_train, columns=feature_names)
        transformed_test = pd.DataFrame(transformed_test, columns=feature_names)
        print(f"{transformed_train=}")
        print(f"{transformed_test=}")
        return (transformed_train, transformed_test)

    def get_future(self, train, test):
        # for_predict = train[train["datetime"] >= self.first_day]
        for_predict = train[train.notna()]
        print(f"{for_predict["trend"]=}")

        lr_predict = LR()
        start_date = for_predict["datetime"].min()

        print(f"{start_date=}")
        X = (for_predict["datetime"] - start_date).dt.days.values.reshape(-1, 1)
        for_test = (test["datetime"] - start_date).dt.days.values.reshape(-1, 1)
        y = for_predict["trend"].values
        print(f"{X.shape=}, {y.shape=}")
        lr_predict.fit(X, y)
        return lr_predict, for_test

    def train_stl(self, train):
        train = train.copy()
        train["y"] = train["y"].replace(0, np.nan)
        # y = y.replace(-1, np.nan)
        train["y"] = train["y"].clip(lower=0)
        train["y"] = train["y"].interpolate(method="linear")

        # print(f"{train["y"]=}")
        # print("0の数:", (train["y"] == 0).sum())
        # print("負の数の数:", (train["y"] < 0).sum())
        # print("欠損(NaN)の数:", train["y"].isna().sum())
        seasonal_week = seasonal_decompose(
            train["y"],
            # np.log(tmp_y),
            period=7,
            model="additive",
            two_sided=False,
            # filt=np.ones(365) / 365,
        )

        train["week_seasonal"] = seasonal_week.seasonal.to_numpy()
        train["y"] = train["y"] - train["week_seasonal"]
        print("負の数の数:", (train["y"] < 0).sum())
        week_min_value = abs(min(train["y"])) + 1
        train["week_min_value"] = week_min_value
        train["y"] = train["y"] + week_min_value
        # print(f"{min(train["y"])=}")
        # print(f"{min(train["y"])=}")
        # print(f"{min(train["y"])=}")
        print("0の数:", (train["y"] == 0).sum())
        print("負の数の数:", (train["y"] < 0).sum())
        print("欠損(NaN)の数:", train["y"].isna().sum())
        print("yの数:", train["y"].shape)
        # tmp_y = train["y"].replace(0, 0.00000001)
        # tmp_y = train["y"].replace(np.nan, 0.00000001)
        # train["y"] = train[""].replace(0

        leap_day_mask = (train["datetime"].dt.month == 2) & (
            train["datetime"].dt.day == 29
        )

        # --------------------------------
        # 1. 2月29日を含むデータでSTL
        # --------------------------------
        seasonal_val = 311
        # result_with_leap_day = STL(
        #    np.log(train["y"]),
        #    period=365,
        #    seasonal= seasonal_val,
        #    robust=True,
        # ).fit()
        result_with_leap_day = seasonal_decompose(
            np.log1p(train["y"]),
            # np.log(tmp_y),
            period=365,
            model="additive",
            two_sided=False,
            # filt=np.ones(365) / 365,
        )

        # --------------------------------
        # 2. 2月29日を除外したデータでSTL
        # --------------------------------
        data_without_leap_day = train.loc[~leap_day_mask]

        # result_without_leap_day = STL(
        #    np.log(data_without_leap_day["y"]),
        #    period=365,
        #    seasonal= seasonal_val,
        #    robust=True
        # ).fit()
        result_without_leap_day = seasonal_decompose(
            np.log1p(data_without_leap_day["y"]),
            period=365,
            model="additive",
            two_sided=False,
            # filt=np.ones(365) / 365,
        )

        # --------------------------------
        # 3. 結果を統合
        # --------------------------------

        # 元データをコピーして結果格納用DataFrameを作成
        result_df = train.copy()

        # 2月29日以外は除外版の結果を使用
        result_df["seasonal"] = float("nan")
        result_df["trend"] = float("nan")
        result_df["resid"] = float("nan")
        # print(f"{leap_day_mask=}")
        # print(f"{result_with_leap_day.trend.shape=}")
        # print(f"{result_with_leap_day.trend.shape=}")
        # print(f"{result_with_leap_day.trend.shape=}")
        # print(f"{result_with_leap_day.trend[0:30]=}")

        result_df.loc[~leap_day_mask, "seasonal"] = (
            result_without_leap_day.seasonal.to_numpy()
        )
        result_df.loc[~leap_day_mask, "trend"] = (
            result_without_leap_day.trend.to_numpy()
        )
        result_df.loc[~leap_day_mask, "resid"] = (
            result_without_leap_day.resid.to_numpy()
        )

        # 2月29日だけ含む版の結果で上書き
        result_df.loc[leap_day_mask, "seasonal"] = (
            result_with_leap_day.seasonal.to_numpy()[leap_day_mask.to_numpy()]
        )
        result_df.loc[leap_day_mask, "trend"] = result_with_leap_day.trend.to_numpy()[
            leap_day_mask.to_numpy()
        ]
        result_df.loc[leap_day_mask, "resid"] = result_with_leap_day.resid.to_numpy()[
            leap_day_mask.to_numpy()
        ]
        print(f"{result_df['trend']=}")
        print(f"{result_df['trend']=}")
        print(f"{result_df['trend'].shape=}")

        train["seasonal"] = result_df["seasonal"]
        train["trend"] = result_df["trend"]
        train["resid"] = result_df["resid"]

        # train["seasonal"] = np.exp(result_df["seasonal"])
        # train["trend"] = np.exp(result_df["trend"])
        # train["resid"] = np.exp(result_df["resid"])
        print(f"{train.columns=}")
        return train

    def train_preprocessing(self, df, test_df):
        df.loc[df["datetime"] == self.first_day, "price_am"] = 0
        df.loc[df["datetime"] == self.first_day, "price_pm"] = 0
        df[df["datetime"] == self.first_day]

        df["year"] = df["datetime"].dt.year
        df["month"] = df["datetime"].dt.month

        # 年・月ごとの平均値を計算
        monthly_mean = df.groupby(["year", "month"])["y"].mean()
        print(f"{monthly_mean=}")
        print(f"{monthly_mean=}")
        print(f"{monthly_mean=}")

        test_month1 = 0
        test_month2 = 0
        test_month3 = 0

        # 前年の1〜3月の平均値を特徴量として追加
        for month in range(1, 4):
            df[f"prev_year_{month}"] = df.apply(
                lambda row: monthly_mean.get((row["year"] - 1, month), float("nan")),
                axis=1,
            )
        test_df["prev_year_1"] = monthly_mean.loc[(2016, 1)]
        test_df["prev_year_2"] = monthly_mean.loc[(2016, 2)]
        test_df["prev_year_3"] = monthly_mean.loc[(2016, 3)]
        print(f"{df.iloc[60:80]=}")
        print(f"{df.iloc[-80:-60]=}")
        test_month_mean = monthly_mean.loc[(2011, slice(1, 3))]
        return df, test_df

    def load(self, frac=1, overwrite=False, train=None, test=None):
        print(f"{os.path.exists(self.PREPOCESSED_PATH)=}")
        if (
            os.path.exists(self.PREPOCESSED_PATH)
            and self.config["overwrite"] is not True
            and overwrite is False
        ):
            print(f"Loading preprocessed dataset from {self.PREPOCESSED_PATH}")
            loaded_data = joblib.load(self.PREPOCESSED_PATH)
            self.data = loaded_data["train"]
            self.test = loaded_data["test"]
            self.label = loaded_data["label"]
            self.target_feature = loaded_data["target_feature"]
            self.test_zero = loaded_data["zero"]
            # self.time = loaded_data["datetime"]
            self.trend = loaded_data["trend"]
            self.seasonal = loaded_data["seasonal"]
            self.week_seasonal = loaded_data["week_seasonal"]
            self.week_min_value = loaded_data["week_min_value"]
            self.future = loaded_data["future"]

            # self.target_feature = self.config["target_feature"]
            self.raw_label = loaded_data["raw_label"]
            self.submit_id = loaded_data["submit_id"]
            self.original_test_id = loaded_data["original_test_id"]

            print(f"Data Load:{self.target_feature=}")
            return

        print("Preprocessing dataset...")

        train_all = pd.read_csv(self.TRAIN_PATH)
        test_all = pd.read_csv(self.TEST_PATH)
        # test_all["datetime"] = pd.to_datetime(test_all[self.config["submit_id"]])
        # self.submit_id = test_all[["datetime"]]

        self.original_test_id = test_all["datetime"]
        train_all["datetime"] = pd.to_datetime(train_all["datetime"])
        test_all["datetime"] = pd.to_datetime(test_all["datetime"])
        # print(f"{train_all.columns=}")

        train_all, test_all = self.train_preprocessing(train_all, test_all)
        train = train_all[train_all["datetime"] >= self.start_day]
        train = train.reset_index()
        train = self.train_stl(train)
        train = train[train["datetime"] >= self.first_day]
        train = train.reset_index()
        # print(f"No.0:{train_all.columns=}")
        # print(f"No.0:{train.columns=}")
        self.future, self.submit_id = self.get_future(train, test_all)
        train.loc[train["close"] == 1, "y"] = 0
        # test_all["datetime"] = for_test
        # self.submit_id = for_test[["datetime"]]

        self.target_feature = self.config["target_feature"]

        train_target = train["y"]

        # model additive
        # print(f"No.1:{np.log1p(train["y"]).shape=}")
        # print(f"No.1:{train["trend"].shape=}")
        # print(f"No.1:{train["seasonal"].shape=}")
        # print(f"No.1:{np.log1p(train["y"])=}")
        # print(f"No.1:{train["trend"]=}")
        # print(f"No.1:{train["seasonal"]=}")
        train["yy"] = np.log1p(train["y"]) - (train["trend"] + train["seasonal"])
        # train["yy"] = train["y"]
        # print(f"No.2:{train["yy"].shape=}")
        # print(f"No.2:{train["yy"].iloc[0:30]=}")
        # print(f"No.2:{train["yy"].iloc[100:130]=}")
        # print(f"No.2:{train["yy"].iloc[300:330]=}")
        # print(f"No.2:{train["yy"].iloc[400:430]=}")
        # print(f"No.2:{np.sum(abs(train['yy']) < 0.01)=}")
        # model multiplicative
        # train["yy"] = train["y"] / (train["trend"] * train["seasonal"])
        # or
        # train["yy"] = train["y"] / (train["trend"])

        train = train.dropna()
        # train = train[train["datetime"] >= "2012-04-01"]
        self.raw_label = train[self.target_feature]
        self.label = train["yy"].astype(np.float32).to_numpy()
        self.data, self.test = self.onehot(train.drop(["y", "yy"], axis=1), test_all)

        train_all = train_all[train_all["price_pm"] != -1]
        test_all["zero"] = test_all["price_pm"] < 0
        self.test_zero = test_all["zero"]

        self.target = train_all["y"].astype(np.float32).to_numpy()
        self.data = self.data.astype(np.float32).to_numpy()
        self.test = self.test.astype(np.float32).to_numpy()
        self.trend = train["trend"]
        self.week_min_value = train["week_min_value"]
        self.seasonal = train["seasonal"]
        self.week_seasonal = train["week_seasonal"]

        # print(f"{self.target[0:30]=}")
        # print(f"{self.target[-50:-20]=}")
        # print(f"{self.label[0:30]=}")
        # print(f"{self.label[-50:-20]=}")
        data_to_save = {
            "train": self.data,
            "test": self.test,
            "label": self.label,
            "test_zero": self.test_zero,
            "submit_id": self.submit_id,
            "target": self.target,
            "trend": self.trend,
            "week_min_value": self.week_min_value,
            "seasonal": self.seasonal,
            "week_seasonal": self.week_seasonal,
            "resid": train["resid"],
            "future": self.future,
            "target_feature": train.columns,
            "raw_label": self.raw_label,
            "original_test_id": self.original_test_id,
        }

        joblib.dump(data_to_save, self.PREPOCESSED_PATH)
        print(f"Preprocessed dataset saved to {self.PREPOCESSED_PATH}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, ndx):
        print("__getitem__ No.1")
        print("__getitem__ No.1")
        print("__getitem__ No.1")
        print("__getitem__ No.1")
        print("data:", self.data.shape)
        print("label:", self.label.shape)
        return (self.data[ndx], self.label[ndx].unsqueeze(-1))

    def get_name(self):
        return self.dateset_name

    def set_name(self, new_name):
        self.dateset_name = new_name
        current_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../")

        self.PREPOCESSED_PATH = self.default_path / "dataset_preprocessed.pkl"

    def get_path(self):
        return (self.TRAIN_PATH, self.TEST_PATH)

    def get_column_number(self):
        # print(f"{self.data.shape=}")
        return self.data.shape[1]

    def get_label_number(self):
        return self.label.shape[0]

    def get_train_dataset(self):
        (train_data, train_label, test_data) = self.get_numpy_data()
        return SimpleDataset(
            train_data,
            train_label,
            0,
            self.dateset_name + "_train" + str(0 + 1),
        )

    def get_test_dataset(self):
        (train_data, train_label, test_data) = self.get_numpy_data()
        return SimpleDataset(
            test_data,
            None,
            0,
            self.dateset_name + "_train" + str(0 + 1),
        )

    def get_base_day(self):
        return datetime.strptime(self.first_day, "%Y-%m-%d").date()

    def get_zero_flag(self):
        return self.test_zero

    def get_week_min_value(self):
        return self.week_min_value
