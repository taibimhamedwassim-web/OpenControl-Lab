
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal


def analyze_system(num, den, show_plot=True):
    """
    Analyze a continuous-time linear system.

    Parameters:
        num: Numerator coefficients.
        den: Denominator coefficients.
        show_plot: Display the step response plot if True.

    Returns:
        Dictionary containing poles, zeros and stability.
    """

    if not den or den[0] == 0:
        raise ValueError("The denominator must have a non-zero leading coefficient.")

    system = signal.TransferFunction(num, den)

    poles = np.roots(den)
    zeros = np.roots(num)

    stable = bool(np.all(np.real(poles) < 0))

    time, response = signal.step(system)

    if show_plot:
        plt.figure(figsize=(8, 5))
        plt.plot(time, response, label="Step response")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Output")
        plt.title("System Step Response")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

    return {
        "poles": poles,
        "zeros": zeros,
        "stable": stable,
        "time": time,
        "response": response
    }


if __name__ == "__main__":
    # Example: G(s) = 1 / (s^2 + 3s + 2)
    result = analyze_system(
        num=[1],
        den=[1, 3, 2]
    )

    print("=== OpenControl Lab ===")
    print("Poles:", result["poles"])
    print("Zeros:", result["zeros"])
    print("Stable:", result["stable"])

def analyze_bode(num, den, show_plot=True):
    """
    Compute and plot the Bode diagram of a continuous-time system.

    Parameters:
        num: Numerator coefficients.
        den: Denominator coefficients.
        show_plot: Display the Bode diagram if True.

    Returns:
        Dictionary containing frequencies, magnitude and phase.
    """

    system = signal.TransferFunction(num, den)

    frequency, magnitude, phase = signal.bode(system)

    if show_plot:
        plt.figure(figsize=(9, 7))

        plt.subplot(2, 1, 1)
        plt.semilogx(frequency, magnitude)
        plt.ylabel("Magnitude (dB)")
        plt.title("Bode Diagram")
        plt.grid(True, which="both")

        plt.subplot(2, 1, 2)
        plt.semilogx(frequency, phase)
        plt.xlabel("Frequency (rad/s)")
        plt.ylabel("Phase (degrees)")
        plt.grid(True, which="both")

        plt.tight_layout()
        plt.show()

    return {
        "frequency": frequency,
        "magnitude": magnitude,
        "phase": phase
    }

def analyze_stability_margins(num, den):
    """
    Calculate gain margin, phase margin and crossover frequencies.

    Returns:
        Dictionary containing:
        - gain_margin_db
        - phase_margin_deg
        - gain_crossover_frequency
        - phase_crossover_frequency
    """

    system = signal.TransferFunction(num, den)

    gain_margin, phase_margin, phase_cross_freq, gain_cross_freq = (
        signal.margin(system)
    )

    if np.isinf(gain_margin):
        gain_margin_db = np.inf
    elif gain_margin == 0:
        gain_margin_db = -np.inf
    else:
        gain_margin_db = 20 * np.log10(gain_margin)

    return {
        "gain_margin_db": gain_margin_db,
        "phase_margin_deg": phase_margin,
        "gain_crossover_frequency": gain_cross_freq,
        "phase_crossover_frequency": phase_cross_freq
    }

def analyze_time_response(num, den, show_plot=True):
    """
    Analyze the time response of a continuous-time system.
    """

    system = signal.TransferFunction(num, den)

    time_step, step_response = signal.step(system)
    time_impulse, impulse_response = signal.impulse(system)

    final_value = step_response[-1]

    if abs(final_value) > 1e-12:
        overshoot = max(
            0,
            (np.max(step_response) - final_value)
            / abs(final_value) * 100
        )
        tolerance = 0.02 * abs(final_value)
        settling_indices = np.where(
            np.abs(step_response - final_value) > tolerance
        )[0]

        settling_time = (
            time_step[settling_indices[-1] + 1]
            if len(settling_indices) > 0
            and settling_indices[-1] + 1 < len(time_step)
            else (0 if len(settling_indices) == 0 else np.inf)
        )
    else:
        overshoot = np.nan
        settling_time = np.nan

    if show_plot:
        plt.figure(figsize=(9, 6))

        plt.subplot(2, 1, 1)
        plt.plot(time_step, step_response)
        plt.title("Step Response")
        plt.ylabel("Output")
        plt.grid(True)

        plt.subplot(2, 1, 2)
        plt.plot(time_impulse, impulse_response)
        plt.title("Impulse Response")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Output")
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    return {
        "time": time_step,
        "step_response": step_response,
        "impulse_time": time_impulse,
        "impulse_response": impulse_response,
        "overshoot_percent": overshoot,
        "settling_time": settling_time
    }


