# Email: 25ds1000231@ds.study.iitm.ac.in
# This is an interactive Marimo notebook demonstrating variable dependencies.

import marimo

app = marimo.App()

# --------------------------
# CELL 1: Load or simulate data
# --------------------------
@app.cell
def _(np, pd):
    # Data flow: this dataset feeds into the analysis cell below
    np.random.seed(42)
    x = np.linspace(1, 100, 100)
    y = 3 * x + np.random.normal(0, 20, size=len(x))
    df = pd.DataFrame({"x": x, "y": y})
    df
    return df


# --------------------------
# CELL 2: Widget definitions
# --------------------------
@app.cell
def _(mo):
    # Slider widget influences the visualization and markdown cell
    slope = mo.ui.slider(1, 10, value=3, label="Select slope")
    slope
    return slope


# --------------------------
# CELL 3: Model Calculation
# --------------------------
@app.cell
def _(df, slope):
    # Data flow: df and slider feed into this calculation
    predicted = slope * df["x"]
    error = (predicted - df["y"]).abs().mean()
    (predicted, error)
    return predicted, error


# --------------------------
# CELL 4: Visualization
# --------------------------
@app.cell
def _(df, predicted, plt):
    plt.plot(df["x"], df["y"], "o", label="Actual")
    plt.plot(df["x"], predicted, "-", label="Predicted")
    plt.legend()
    plt.title("Actual vs Predicted Regression Fit")
    plt.xlabel("x")
    plt.ylabel("y")
    plt
    return


# --------------------------
# CELL 5: Dynamic Markdown Output
# --------------------------
@app.cell
def _(error, slope, mo):
    # Documentation + dynamic output
    mo.md(f"""
    ## 📊 Model Fit Summary
    - Selected slope: **{slope}**
    - Mean absolute error: **{error:.2f}**

    Changing the slider automatically recomputes:
    - Predictions
    - Error metric
    - Visualization
    """)
    return


# --------------------------
# IMPORTS (shared)
# --------------------------
@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import marimo as mo
    return mo, np, pd, plt


if __name__ == "__main__":
    app.run()
