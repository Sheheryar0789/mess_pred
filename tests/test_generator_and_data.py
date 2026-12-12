import pandas as pd
import pytest

from generate_mess_data import OUTPUT_COLUMNS, generate_data
from model import DataValidationError, validate_dataset


def test_generator_returns_required_schema_and_values():
    data = generate_data(days=30, seed=42)

    assert data.columns.tolist() == OUTPUT_COLUMNS
    assert len(data) == 60
    assert data["weekday"].between(1, 7).all()
    assert set(data["meal"]) == {"lunch", "dinner"}
    assert set(data["shortage_flag"].unique()).issubset({0, 1})
    assert data["food_quantity"].gt(0).all()
    assert (data["food_quantity"] % 5 == 0).all()


def test_generator_is_reproducible_for_same_seed():
    pd.testing.assert_frame_equal(
        generate_data(days=20, seed=7),
        generate_data(days=20, seed=7),
    )


def test_data_validation_rejects_an_invalid_weekday():
    data = generate_data(days=30, seed=42)
    data.loc[0, "weekday"] = 8

    with pytest.raises(DataValidationError, match="weekday"):
        validate_dataset(data)
