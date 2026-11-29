
# OpenControl Lab

An open-source Python toolkit for automatic control system analysis and simulation.

## Overview

OpenControl Lab is a Python-based educational project designed to help students, researchers, and engineers analyze continuous-time linear control systems.

The project provides tools for:

- Transfer function representation.
- Pole and zero calculation.
- Stability analysis.
- Step response simulation.
- Graphical visualization of system responses.
- Automated software testing.

## Features

- Analyze continuous-time transfer functions.
- Calculate system poles and zeros.
- Determine asymptotic stability.
- Simulate step responses.
- Visualize system behavior using Matplotlib.
- Run automated tests using pytest.

## Installation

Clone the repository:

```bash
git clone https://github.com/taibimhamedwassim-web/OpenControl-Lab.git
cd OpenControl-Lab
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the main program:

```bash
python main.py
```

Example system:

\[
G(s) = \frac{1}{s^2+3s+2}
\]

The program calculates the poles, zeros, stability and step response.

## Running tests

Execute:

```bash
pytest
```

## Technologies

- Python
- NumPy
- SciPy
- Matplotlib
- Pytest

## Project status

This project is under active development. Contributions, suggestions and feedback are welcome.

## License

This project is distributed under the MIT License.
