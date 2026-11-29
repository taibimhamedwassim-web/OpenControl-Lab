OpenControl-Lab

A Python toolkit for control systems analysis and simulation.

OpenControl-Lab is an open-source Python project designed to simplify the analysis and simulation of automatic control systems. It provides tools for studying system stability, time responses, frequency responses, MIMO systems, controllability and observability.

The project is currently under development.

Features

* System Analysis: Calculate poles, zeros and determine system stability.
* Bode Analysis: Generate Bode diagrams showing magnitude and phase.
* Stability Margins: Calculate gain margin and phase margin.
* Time Response: Analyze step and impulse responses, overshoot and settling time.
* MIMO Systems: Analyze and simulate multiple-input multiple-output systems.
* Controllability and Observability: Evaluate system controllability and observability using state-space representations.

Requirements

* Python 3.11 or later
* NumPy
* SciPy
* Matplotlib
* Python Control
* Pytest

Installation

Clone the repository:

git clone https://github.com/taibimhamedwassim-web/OpenControl-Lab.git

Navigate to the project directory:

cd OpenControl-Lab

Install the dependencies:

pip install -r requirements.txt

Usage

Import the functions directly from main.py.

1. System Analysis

from main import analyze_system
result = analyze_system(
    num=[1],
    den=[1, 3, 2],
    show_plot=True
)
print("Poles:", result["poles"])
print("Zeros:", result["zeros"])
print("Stable:", result["stable"])

2. Bode Analysis

from main import analyze_bode
result = analyze_bode(
    num=[1],
    den=[1, 3, 2]
)

3. Stability Margins

from main import analyze_stability_margins
result = analyze_stability_margins(
    num=[1],
    den=[1, 3, 2]
)
print(result)

4. Time Response

from main import analyze_time_response
result = analyze_time_response(
    num=[1],
    den=[1, 3, 2]
)
print("Overshoot:", result["overshoot"])
print("Settling time:", result["settling_time"])

Running Tests

Run the automated test suite with:

python -m pytest -v

The project also uses GitHub Actions to automatically execute tests when changes are pushed or pull requests are submitted to the main branch.

Project Structure

OpenControl-Lab/
│
├── main.py
├── requirements.txt
├── README.md
│
├── tests/
│   └── test_analysis.py
│
└── .github/
    └── workflows/
        └── tests.yml

Roadmap

* [x]	Basic system stability analysis
* [x]	Bode analysis
* [x]	Stability margins
* [x]	Step and impulse responses
* [x]	MIMO system analysis
* [x]	Controllability and observability analysis
* [x]	Automated tests with GitHub Actions
* [ ]	Improve numerical validation and edge-case handling
* [ ]	Add more advanced control analysis tools
* [ ]	Organize the project as an installable Python package
* [ ]	Publish the package on PyPI

Contributing

Contributions, suggestions and bug reports are welcome.

If you would like to contribute, feel free to open an issue or submit a pull request.

Author

Mhamed Wassim Taibi

GitHub: @taibimhamedwassim-web

License

License information will be added when the project license is established.