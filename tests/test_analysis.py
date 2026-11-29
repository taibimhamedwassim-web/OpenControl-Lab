from main import analyze_system, analyze_bode
import numpy as np
import pytest
from main import analyze_time_response
from main import analyze_mimo

from main import analyze_system, analyze_bode, analyze_stability_margins

from main import analyze_system

from main import (
    analyze_system,
    analyze_bode,
    analyze_stability_margins,
    analyze_time_response,
    analyze_mimo,
    analyze_controllability_observability
)
def test_stable_system():
    result = analyze_system(
        num=[1],
        den=[1, 3, 2],
        show_plot=False
    )

    assert result["stable"] is True


def test_unstable_system():
    result = analyze_system(
        num=[1],
        den=[1, -1],
        show_plot=False
    )

    assert result["stable"] is False


def test_poles():
    result = analyze_system(
        num=[1],
        den=[1, 3, 2],
        show_plot=False
    )

    assert np.allclose(
        np.sort(result["poles"]),
        [-2, -1]
    )


def test_step_response():
    result = analyze_system(
        num=[1],
        den=[1, 3, 2],
        show_plot=False
    )

    assert len(result["time"]) > 0
    assert len(result["response"]) > 0


def test_invalid_denominator():
    with pytest.raises(ValueError):
        analyze_system(
            num=[1],
            den=[0, 1],
            show_plot=False
        )

from main import analyze_bode


def test_bode_analysis():
    result = analyze_bode(
        num=[1],
        den=[1, 3, 2],
        show_plot=False
    )

    assert len(result["frequency"]) > 0
    assert len(result["magnitude"]) > 0
    assert len(result["phase"]) > 0

def test_stability_margins():
    result = analyze_stability_margins(
        num=[1],
        den=[1, 3, 2]
    )

    assert "gain_margin_db" in result
    assert "phase_margin_deg" in result
    assert "gain_crossover_frequency" in result
    assert "phase_crossover_frequency" in result

def test_time_response():
    result = analyze_time_response(
        num=[1],
        den=[1, 3, 2],
        show_plot=False
    )

    assert len(result["step_response"]) > 0
    assert len(result["impulse_response"]) > 0
    assert result["settling_time"] >= 0

def test_mimo_analysis():
    A = [[-1, 0],
         [0, -2]]

    B = [[1, 0],
         [0, 1]]

    C = [[1, 0],
         [0, 1]]

    D = [[0, 0],
         [0, 0]]

    result = analyze_mimo(
        A, B, C, D,
        show_plot=False
    )

    assert result["stable"] is True
    assert result["n_inputs"] == 2
    assert result["n_outputs"] == 2
    assert result["responses"].shape == (2, 2, 1000)

from main import analyze_controllability_observability


def test_controllable_and_observable_system():
    A = [[0, 1],
         [0, 0]]

    B = [[0],
         [1]]

    C = [[1, 0]]

    result = analyze_controllability_observability(A, B, C)

    assert result["controllable"] is True
    assert result["observable"] is True
    assert result["controllability_rank"] == 2
    assert result["observability_rank"] == 2


def test_uncontrollable_system():
    A = [[-1, 0],
         [0, -2]]

    B = [[1],
         [0]]

    C = [[1, 0]]

    result = analyze_controllability_observability(A, B, C)

    assert result["controllable"] is False
    assert result["observable"] is False



