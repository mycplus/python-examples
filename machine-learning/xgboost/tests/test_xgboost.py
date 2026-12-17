"""Tests for the XGBoost additive identity, datasets and measured behaviour."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data


class TestAdditive(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model = XGBRegressor(
            n_estimators=3, learning_rate=0.5, max_depth=1, random_state=0, n_jobs=1
        ).fit(data.TINY_X, data.TINY_Y)
        booster = model.get_booster()
        matrix = xgb.DMatrix(data.TINY_X)
        cls.margin = booster.predict(matrix, output_margin=True)
        cls.contributions = booster.predict(matrix, pred_contribs=True)
        cls.leaves = booster.predict(matrix, pred_leaf=True).astype(int)
        config = json.loads(booster.save_config())
        cls.base = float(config["learner"]["learner_model_param"]["base_score"].strip("[]"))
        frame = booster.trees_to_dataframe()
        leaf_rows = frame[frame["Feature"] == "Leaf"]
        cls.leaf_value = {
            (int(row["Tree"]), int(row["Node"])): float(row["Gain"]) for _, row in leaf_rows.iterrows()
        }
        cls.manual = np.array(
            [
                cls.base
                + sum(cls.leaf_value[(tree, int(cls.leaves[row, tree]))] for tree in range(cls.leaves.shape[1]))
                for row in range(cls.leaves.shape[0])
            ]
        )
        cls.predictions = model.predict(data.TINY_X)

    def test_base_score(self) -> None:
        self.assertAlmostEqual(self.base, 6.75, places=8)

    def test_first_leaf_values(self) -> None:
        values = [self.leaf_value[(tree, int(self.leaves[0, tree]))] for tree in range(3)]
        np.testing.assert_allclose(values, [-1.1, -0.620833, -0.843056], atol=1e-5)

    def test_manual_matches_margin(self) -> None:
        self.assertLess(float(np.max(np.abs(self.manual - self.margin))), 1e-5)

    def test_contributions_sum_to_margin(self) -> None:
        self.assertLess(float(np.max(np.abs(self.contributions.sum(axis=1) - self.margin))), 1e-5)

    def test_prediction_is_margin(self) -> None:
        self.assertLess(float(np.max(np.abs(self.predictions - self.margin))), 1e-6)


class TestData(unittest.TestCase):
    def test_diabetes_shapes(self) -> None:
        x_train, x_test, _y_train, _y_test = data.load_diabetes_split()
        self.assertEqual(tuple(x_train.shape), (309, 10))
        self.assertEqual(tuple(x_test.shape), (133, 10))

    def test_breast_shapes(self) -> None:
        x_train, x_test, _, _ = data.load_breast_split()
        self.assertEqual(tuple(x_train.shape), (398, 30))
        self.assertEqual(tuple(x_test.shape), (171, 30))


class TestBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.x_train, cls.x_test, cls.y_train, cls.y_test = data.load_diabetes_split()

    def test_fifty_trees_beat_four_hundred(self) -> None:
        model_50 = XGBRegressor(n_estimators=50, learning_rate=0.05, max_depth=3, random_state=0, n_jobs=1).fit(self.x_train, self.y_train)
        model_400 = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, random_state=0, n_jobs=1).fit(self.x_train, self.y_train)
        rmse_50 = root_mean_squared_error(self.y_test, model_50.predict(self.x_test))
        rmse_400 = root_mean_squared_error(self.y_test, model_400.predict(self.x_test))
        self.assertLess(rmse_50, rmse_400)

    def test_fifty_trees_beat_single_tree(self) -> None:
        model = XGBRegressor(n_estimators=50, learning_rate=0.05, max_depth=3, random_state=0, n_jobs=1).fit(self.x_train, self.y_train)
        tree = DecisionTreeRegressor(random_state=0).fit(self.x_train, self.y_train)
        self.assertLess(
            root_mean_squared_error(self.y_test, model.predict(self.x_test)),
            root_mean_squared_error(self.y_test, tree.predict(self.x_test)),
        )

    def test_breast_cancer_ranking(self) -> None:
        x_train, x_test, y_train, y_test = data.load_breast_split()
        xgb_model = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=0, n_jobs=1).fit(x_train, y_train)
        sk_model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=0).fit(x_train, y_train)
        ada = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=200, random_state=0
        ).fit(x_train, y_train)
        xgb_accuracy = accuracy_score(y_test, xgb_model.predict(x_test))
        sk_accuracy = accuracy_score(y_test, sk_model.predict(x_test))
        ada_accuracy = accuracy_score(y_test, ada.predict(x_test))
        self.assertAlmostEqual(xgb_accuracy, 0.9532, places=4)
        self.assertGreater(xgb_accuracy, sk_accuracy)
        self.assertGreater(ada_accuracy, xgb_accuracy)


if __name__ == "__main__":
    unittest.main()
