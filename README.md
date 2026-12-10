# ppg_pipeline

Code for my Meng 3rd Year project

Zero-dependency, pure-Python PPG signal processing pipeline with optional 3-axis accelerometer motion mitigation, VPG/APG derivatives, HR/PRV/SpO2 metrics, and an optional C++ engine (`cpp/`).

## Quick Setup - MacOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python3 -m unittest discover -s tests -v
```
## Quick Setup - Windows

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
```