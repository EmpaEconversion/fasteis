<h1 align="center">
  <img src="https://github.com/user-attachments/assets/87f057ee-d9a8-41fc-bdc2-81f848123185" width="400" align="center" alt="fasteis">
</h1>

<br>

[![Docs](https://img.shields.io/badge/docs-gh--pages-blue.svg)](https://empaeconversion.github.io/fasteis/)
[![PyPI version](https://img.shields.io/pypi/v/fasteis.svg)](https://pypi.org/project/fasteis/)


> [!WARNING]
> In early development, not yet suitable for use in production

A library for simulating EIS with equivalent circuits.

`fasteis` uses a few tricks to try to make equivalent circuit fitting faster and more reliable:

- Small convolutional neural networks are used to automatically get good initial fit parameters
- It is written in Rust with fast and numerically stable maths

There are many open-source EIS analysis libraries available.
The `DearEIS` [JOSS paper](https://joss.theoj.org/papers/10.21105/joss.04808)
includes more complete a useful summary of capabilities. These packages are more
mature, and contain additional functionality like Kramers-Kronig testing and
Distribution of Relaxation Times (DRT) analysis.

- [`pyimpspec`](https://github.com/vyrjana/pyimpspec) / [`DearEIS`](https://github.com/vyrjana/DearEIS)
- [`impedance.py`](https://github.com/ECSHackWeek/impedance.py)
- [`PyEIS`](https://github.com/kbknudsen/PyEIS)
- [`Zahner-Analysis-Python`](https://github.com/Zahner-elektrik/Zahner-Analysis-Python)
- [`AutoEIS`](https://github.com/AUTODIAL/AutoEIS)

The aim of `fasteis` is to be a small, fast, equivalent-circuit fitter that can
be used in Python data-pipelines without heavy dependencies.
It is also an experiment in using CNNs to help automate fitting.

Quickstart:
```bash
pip install fasteis
```
```python
import fasteis

circuit = fasteis.Circuit("R0-(CPE1,R1-W1)")
result = circuit.fit(f, Z)
```

See the [docs](https://empaeconversion.github.io/fasteis/) for more details.
