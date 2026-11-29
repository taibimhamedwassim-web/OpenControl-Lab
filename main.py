
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import control


# ============================================================
# 1. Transfer function analysis
# ============================================================

def analyze_system(num, den, show_plot=True):
    """Analyze poles, zeros and asymptotic stability."""

    den = np.asarray(den, dtype=float)
    num = np.asarray(num, dtype=float)

    if den.ndim != 1 or len(den) == 0 or den[0] == 0:
        raise ValueError("Invalid denominator.")

    if num.ndim != 1 or len(num) == 0:
        raise ValueError("Invalid numerator.")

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


# ============================================================
# 2. Bode analysis
# ============================================================

def analyze_bode(num, den, show_plot=True):
    """Compute and plot the Bode diagram."""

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


# ============================================================
# 3. Stability margins
# ============================================================

def analyze_stability_margins(num, den):
    """Calculate gain margin and phase margin."""

    system = control.TransferFunction(num, den)

    gm, pm, wcg, wcp = control.margin(system)

    if np.isinf(gm):
        gm_db = np.inf
    elif gm == 0:
        gm_db = -np.inf
    else:
        gm_db = 20 * np.log10(gm)

    return {
        "gain_margin_db": gm_db,
        "phase_margin_deg": pm,
        "gain_crossover_frequency": wcp,
        "phase_crossover_frequency": wcg
    }


# ============================================================
# 4. Time response analysis
# ============================================================

def analyze_time_response(num, den, show_plot=True):
    """Analyze step and impulse responses."""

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

        outside = np.where(
            np.abs(step_response - final_value) > tolerance
        )[0]

        if len(outside) == 0:
            settling_time = 0.0
        elif outside[-1] + 1 < len(time_step):
            settling_time = time_step[outside[-1] + 1]
        else:
            settling_time = np.inf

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


# ============================================================
# 5. MIMO system analysis
# ============================================================

def analyze_mimo(A, B, C, D, time=None, show_plot=True):
    """Analyze a continuous-time MIMO state-space system."""

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)
    D = np.asarray(D, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("A must be a non-empty square matrix.")

    n_states = A.shape[0]

    if B.ndim != 2 or B.shape[0] != n_states or B.shape[1] == 0:
        raise ValueError("Invalid dimensions for B.")

    if C.ndim != 2 or C.shape[1] != n_states or C.shape[0] == 0:
        raise ValueError("Invalid dimensions for C.")

    n_inputs = B.shape[1]
    n_outputs = C.shape[0]

    if D.shape != (n_outputs, n_inputs):
        raise ValueError("Invalid dimensions for D.")

    if not all(np.all(np.isfinite(M)) for M in (A, B, C, D)):
        raise ValueError("Matrices must contain finite values.")

    system = signal.StateSpace(A, B, C, D)

    eigenvalues = np.linalg.eigvals(A)
    stable = bool(np.all(np.real(eigenvalues) < 0))

    if time is None:
        time = np.linspace(0, 10, 1000)
    else:
        time = np.asarray(time, dtype=float)

    if (
        time.ndim != 1
        or len(time) < 2
        or not np.all(np.isfinite(time))
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Time must be finite and strictly increasing.")

    responses = np.zeros((n_inputs, n_outputs, len(time)))

    for j in range(n_inputs):
        u = np.zeros((len(time), n_inputs))
        u[:, j] = 1.0

        _, y, _ = signal.lsim(system, U=u, T=time)

        if n_outputs == 1:
            y = y.reshape(-1, 1)

        responses[j] = y.T

    if show_plot:
        fig, axes = plt.subplots(
            n_outputs,
            n_inputs,
            figsize=(5 * n_inputs, 3 * n_outputs),
            squeeze=False
        )

        for i in range(n_outputs):
            for j in range(n_inputs):
                axes[i, j].plot(time, responses[j, i])
                axes[i, j].set_title(
                    f"Input u{j+1} -> Output y{i+1}"
                )
                axes[i, j].set_xlabel("Time (seconds)")
                axes[i, j].set_ylabel("Output")
                axes[i, j].grid(True)

        plt.tight_layout()
        plt.show()

    return {
        "eigenvalues": eigenvalues,
        "stable": stable,
        "n_inputs": n_inputs,
        "n_outputs": n_outputs,
        "time": time,
        "responses": responses
    }


# ============================================================
# 6. Controllability and observability
# ============================================================

def analyze_controllability_observability(A, B, C):
    """Analyze controllability and observability."""

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("A must be a non-empty square matrix.")

    n = A.shape[0]

    if B.ndim != 2 or B.shape[0] != n or B.shape[1] == 0:
        raise ValueError("Invalid dimensions for B.")

    if C.ndim != 2 or C.shape[1] != n or C.shape[0] == 0:
        raise ValueError("Invalid dimensions for C.")

    if not all(np.all(np.isfinite(M)) for M in (A, B, C)):
        raise ValueError("Matrices must contain finite values.")

    controllability_blocks = []
    power = np.eye(n)

    for _ in range(n):
        controllability_blocks.append(power @ B)
        power = power @ A

    controllability_matrix = np.hstack(controllability_blocks)

    observability_blocks = []
    power = np.eye(n)

    for _ in range(n):
        observability_blocks.append(C @ power)
        power = power @ A

    observability_matrix = np.vstack(observability_blocks)

    controllability_rank = np.linalg.matrix_rank(
        controllability_matrix
    )

    observability_rank = np.linalg.matrix_rank(
        observability_matrix
    )

    return {
        "controllability_matrix": controllability_matrix,
        "observability_matrix": observability_matrix,
        "controllability_rank": controllability_rank,
        "observability_rank": observability_rank,
        "controllable": bool(controllability_rank == n),
        "observable": bool(observability_rank == n)
    }


# ============================================================
# Example
# ============================================================

if __name__ == "__main__":

    result = analyze_system(
        num=[1],
        den=[1, 3, 2]
    )

    print("=== OpenControl Lab ===")
    print("Poles:", result["poles"])
    print("Zeros:", result["zeros"])
    print("Stable:", result["stable"])
