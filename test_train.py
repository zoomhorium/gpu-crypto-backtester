from train import stack_survivors
from models import NoSurvivorsError
import pytest
import numpy as np
from train import in_range_check
import cupy as cp

def test_stack_survivors_empty_raises():
    with pytest.raises(NoSurvivorsError):
        stack_survivors([], 170, 2018, 2020)
def test_stack_survivors_stacks():
    best_params_list = []
    chunk_data = np.column_stack([
                        200,

                        10,
                        10,
                        10,
                        10,
                        10,
                        10,
                        10,
                        10
                    ])
    best_params_list.append(chunk_data)
    best_params_list.append(chunk_data)
    best_params_list.append(chunk_data)
    best_params_list.append(chunk_data)
    best_params = stack_survivors(best_params_list, 170, 2018, 2020)
    assert best_params.shape == (4, 9),        "WRONG SHAPE"

def test_in_range_check_too_big():
    with pytest.raises(IndexError) as error:
        in_range_check(np.array([8]), 8, "n")
    assert str(error.value) == "n index out of range: allowed 0 to 7, got [8]"
def test_in_range_check_too_small():
    with pytest.raises(IndexError) as error:
            in_range_check(np.array([-1]), 8, "n")
    assert str(error.value) == "n index out of range: allowed 0 to 7, got [-1]"
def test_in_range_check_silent():
    in_range_check(np.array([0, 3, 7]), 8, "n")
def test_in_range_check_few_values():
    with pytest.raises(IndexError) as error:
        in_range_check(np.array([8, 8, 9]), 8, "n")
    assert str(error.value) == "n index out of range: allowed 0 to 7, got [8 9]"
def test_in_range_check_few_cupy():
    with pytest.raises(IndexError) as error:
        in_range_check(cp.array([-1]), 8, "n")
    assert str(error.value) == "n index out of range: allowed 0 to 7, got [-1]"
if __name__ == "__main__":
    test_in_range_check_few_cupy()
    test_in_range_check_few_values()
    test_in_range_check_silent()
    test_in_range_check_too_big()
    test_in_range_check_too_small()
    test_stack_survivors_empty_raises()
    test_stack_survivors_stacks()
    print("TESTS PASSED")
