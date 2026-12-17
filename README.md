# Curve-Fitting Calculator — Run-Time Polynomial Selection

A Python desktop app (Tkinter + Matplotlib) that fits **least-squares polynomial models** to user data and shows
**every step of the calculation**: the summation table, the normal equations, the matrix solution and the final
polynomial, with a plot of the fitted curve.

Numerical Analysis Lab (GSL-321) project, BS Computer Engineering, Bahria University Islamabad.

![Fitted curve](screenshots/graph.png)

## Models

The user picks the model at run time:

| # | Model | Form |
|---|---|---|
| 1 | Straight line | y = a + bx |
| 2 | 2nd order through origin | y = ax + bx² |
| 3 | 2nd-order polynomial | y = a + bx + cx² |
| 4 | 3rd order through origin | y = ax + bx² + cx³ |

## What it shows

1. **Data entry and validation**: at least five (x, y) points, with bad input rejected
2. **Summation table**: Σx, Σx², Σxy … needed for the normal equations
3. **Normal equations**: the linear system written out in full
4. **Matrix method**: solves **A·c = B** for the coefficients
5. **Final polynomial** with errors and R²
6. **Graph**: data points and the fitted curve
7. **Compare All 4 Models**: fits every model to the same data and reports the best one

## Screenshots

| Input | Summation table | Normal equations |
|---|---|---|
| ![](screenshots/input-window.png) | ![](screenshots/summation-output.png) | ![](screenshots/normal-equations.png) |

| Matrix method | Final polynomial | Dataset check |
|---|---|---|
| ![](screenshots/matrix-method.png) | ![](screenshots/final-polynomial.png) | ![](screenshots/dataset-verification.png) |

## Run it

```bash
pip install -r requirements.txt
python curve_fitting_gui.py
```

`tkinter` ships with Python on Windows and macOS. On Linux install it with `sudo apt install python3-tk`.

## Files

```
curve_fitting_gui.py   The whole application (UI, numerics, plotting)
requirements.txt       numpy, matplotlib
screenshots/           UI screenshots
docs/report.pdf        Lab report: theory, method, results and conditioning discussion
```
