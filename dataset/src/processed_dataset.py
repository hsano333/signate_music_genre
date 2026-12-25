from torch.utils.data import Dataset
from sklearn import preprocessing
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from dataset.src.simple_dataset import SimpleDataset
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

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

import joblib

import pandas as pd
import os
import cv2
from torchvision import transforms


class ProcessedDataset(Dataset):
    def __init__(self, config, name="processed_dataset"):
        current_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../")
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

        lr_predict = LR()
        start_date = for_predict["datetime"].min()

        print(f"{start_date=}")
        X = (for_predict["datetime"] - start_date).dt.days.values.reshape(-1, 1)
        for_test = (test["datetime"] - start_date).dt.days.values.reshape(-1, 1)
        print(f"{X.shape=}, {y.shape=}")
        lr_predict.fit(X, y)
        return lr_predict, for_test

    def my_preprocessing(self, train_df, test_df):
        genere = train_df[["genre"]]

        # all_df = pd.concat([train_df.drop(columns=["genre"]), test_df], axis=1)
        all_df = pd.concat(
            [train_df.drop(columns=["genre"]), test_df], axis=0
        ).reset_index(drop=True)

        split_df = all_df["tempo"].str.split("-", n=1, expand=True)
        all_df["lower_tempo"] = split_df[0].astype(np.int64)
        all_df["upper_tempo"] = split_df[1].astype(np.int64)
        all_df = all_df.drop(columns=["tempo"])

        numeric_cols = [
            "popularity",
            "duration_ms",
            "acousticness",
            "positiveness",
            "danceability",
            "loudness",
            "energy",
            "liveness",
            "speechiness",
            "instrumentalness",
            "lower_tempo",
            "upper_tempo",
        ]  # 標準化したい数値列
        categorical_cols = [
            "region",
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
        tmp_train = all_df

        select_columns = categorical_cols + numeric_cols

        # df_concat = pd.concat(
        #     [tmp_train[select_columns], test[select_columns]], axis=0, ignore_index=True
        # )
        # print(f"{df_concat.shape=}")
        # print(f"{df_concat.columns=}")
        train_df = all_df[all_df["index"] <= 4045]
        test_df = all_df[all_df["index"] > 4045]
        preprocessor.fit(train_df)
        # print(f"{tmp_train.shape=}")
        # print(f"{test.shape=}")
        transformed_train = preprocessor.transform(train_df)
        transformed_test = preprocessor.transform(test_df)

        feature_names = preprocessor.get_feature_names_out()
        transformed_train = pd.DataFrame(transformed_train, columns=feature_names)
        transformed_test = pd.DataFrame(transformed_test, columns=feature_names)

        if "remainder__index" in transformed_train.columns:
            transformed_train = transformed_train.drop(columns=["remainder__index"])
        if "remainder__index" in transformed_test.columns:
            transformed_test = transformed_test.drop(columns=["remainder__index"])

        return transformed_train, transformed_test, genere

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
            self.label_number = loaded_data["label_number"]
            # self.target_feature = loaded_data["target_feature"]
            # self.time = loaded_data["datetime"]
            self.future = loaded_data["future"]

            self.target_feature = self.config["target_feature"]
            self.raw_label = loaded_data["raw_label"]
            self.submit_id = loaded_data["submit_id"]
            self.original_test_id = loaded_data["original_test_id"]

            # print(f"Data Load:{self.target_feature=}")
            return

        print("Preprocessing dataset...")

        train_all = pd.read_csv(self.TRAIN_PATH)
        test_all = pd.read_csv(self.TEST_PATH)

        self.submit_id = test_all["index"]
        self.original_test_id = test_all["index"]
        self.target_feature = self.config["target_feature"]
        self.raw_label = train_all[self.target_feature]
        self.target = train_all[self.target_feature].astype(np.int64).to_numpy()

        train_all, test_all, self.label = self.my_preprocessing(train_all, test_all)
        print(f"{train_all.columns=}")
        print(f"{test_all.columns=}")

        self.data = train_all
        self.test = test_all

        # self.label = train["yy"].astype(np.float32).to_numpy()
        # self.data, self.test = self.onehot(train.drop(["y", "yy"], axis=1), test_all)

        # self.target = train_all["y"].astype(np.float32).to_numpy()
        self.data = self.data.astype(np.float32).to_numpy()
        self.test = self.test.astype(np.float32).to_numpy()

        unique = self.raw_label.unique()
        self.le = LabelEncoder()
        raw_np_label = self.le.fit_transform(self.label)
        # print(f"{raw_np_label.shape=}")
        # self.label = torch.from_numpy(raw_np_label)
        self.label = raw_np_label
        self.label_number = unique.shape[0]

        data_to_save = {
            "train": self.data,
            "test": self.test,
            "label": self.label,
            "label_number": self.label_number,
            "submit_id": self.submit_id,
            "target": self.target,
            "target_feature": self.target_feature,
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
        return self.label_number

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
