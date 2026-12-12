import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tensorflow")  # the light CI job has no TensorFlow

from src.data import parse_filename, split_dataframe


def test_parse_valid():
    assert parse_filename("25_1_2_20170116174525125.jpg.chip.jpg") == {"age": 25, "gender": 1, "race": 2}


def test_parse_invalid():
    assert parse_filename("39_1_20170116174525125.jpg.chip.jpg") is None  # race missing
    assert parse_filename("abc_0_0_2017.jpg") is None
    assert parse_filename("30_3_0_2017.jpg") is None  # bad gender


def test_split_is_disjoint_and_complete():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "path": [f"{i}.jpg" for i in range(1000)],
        "age": rng.integers(1, 90, 1000),
        "gender": rng.integers(0, 2, 1000),
        "race": rng.integers(0, 5, 1000),
    })
    df["age_group"] = pd.cut(df.age, [0, 20, 40, 60, 200])
    s = split_dataframe(df, 0.15, 0.15, 42)
    paths = [set(p.path) for p in (s.train, s.val, s.test)]
    assert sum(map(len, paths)) == 1000
    assert not (paths[0] & paths[1]) and not (paths[0] & paths[2]) and not (paths[1] & paths[2])
    assert abs(len(s.test) - 150) <= 2
