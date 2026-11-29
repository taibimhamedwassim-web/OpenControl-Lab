
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal


def analyze_system(num, den):
    """
    Analyze a continuous-time transfer function.

    Parameters:
        num: Numerator coefficients
        den: Denominator coefficients
    """

    system = signal.TransferFunction(num, den)

    poles = np.roots(den)
    zeros = np.roots(num)

    stable = all(pole.real < 0 for pole in poles)

    print("=== OpenControl Lab ===")
    print("Poles:", poles)
    print("Zeros:", zeros)
    print("Stable:", stable)

    time, response = signal.step(system)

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
        "stable": stable
    }


if __name__ == "__main__":
    # Example: G(s) = 1 / (s^2 + 3s + 2)
    result = analyze_system(
        num=[1],
        den=[1, 3, 2]
    )
