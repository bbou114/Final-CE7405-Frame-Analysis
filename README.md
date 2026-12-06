# CE 7405 — Frame Analysis and Optimization Tool

Interactive analysis and optimization of multi-story frames with semi-rigid beam-column connections.

## Online Application

[Launch the Streamlit Application](https://final-ce7405-frame-analysis-8oqtjhedhtovotcly827l3.streamlit.app/)

The online version runs directly in a web browser without installing Python.

## Features

- Two-dimensional frame analysis using the direct stiffness method
- Rigid, semi-rigid, and pinned beam-column connections
- Manual connection stiffness adjustments
- Interstory drift and structural response visualization
- Connection sensitivity mapping
- Greedy optimization of connection upgrades

## Running Locally (Windows)

Requires Python 3.12.

1. Download this repository using **Code → Download ZIP**.
2. Extract the ZIP and open PowerShell in the project folder.
3. Create a virtual environment:

   `py -3.12 -m venv .venv`

4. Install dependencies:

   `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`

5. Launch the application:

   `.\.venv\Scripts\python.exe -m streamlit run app.py`

6. Open `http://localhost:8501` in a browser.

## Verification

- **B1:** Cantilever analytical solution
- **B2:** Portal-frame independent slope-deflection solution
- **B3:** Semi-rigid connection formulation and equilibrium
- **B4:** Greedy optimization compared with exhaustive enumeration on a small frame

The project also includes numerical equilibrium, sensitivity mapping, and optimization consistency checks.

## Limitations

This tool uses first-order linear-elastic two-dimensional frame analysis. It is intended for educational and preliminary comparisons, not building-code design approval. Greedy optimization does not guarantee a globally optimal solution.
