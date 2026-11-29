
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
