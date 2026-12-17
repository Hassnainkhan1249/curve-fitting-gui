"""
===============================================================================
 Numerical Analysis Lab Project  —  GUI VERSION
 Curve-Fitting Calculator with Run-Time Polynomial Selection
===============================================================================
 A Tkinter desktop application that fits one of four least-squares models
 to user-entered (x, y) data:

     Model 1 :  y = a + bx                (straight line)
     Model 2 :  y = ax + bx²              (2nd order, through origin)
     Model 3 :  y = a + bx + cx²          (2nd order polynomial)
     Model 4 :  y = ax + bx² + cx³        (3rd order, through origin)

 Window layout
 -------------
   LEFT  : 1. model drop-down list (chosen at run time),
           2. data-entry table (add / remove points, sample data, reset,
              live point counter),
           3. action buttons and the 'show residuals' graph option.
   RIGHT : tabs showing every stage of the calculation
             1. Dataset       – validation and confirmation
             2. Summations    – working table + Σ summary table
             3. Normal Eqns   – symbolic and numeric normal equations
             4. Matrix Method – A, B, det(A), A⁻¹ and X = A⁻¹B
             5. Result        – final polynomial (4 d.p.), errors, R²
             6. Graph         – data points + best-fit curve (embedded)

 Method (general least squares)
 ------------------------------
 Each model is  y = Σ_j coef_j · x^(p_j)  for a list of powers p:
     Model 1 -> p = [0, 1]      Model 2 -> p = [1, 2]
     Model 3 -> p = [0, 1, 2]   Model 4 -> p = [1, 2, 3]
 Minimising E = Σ (y − Σ_j coef_j x^p_j)² and setting ∂E/∂coef_k = 0 gives
     Σ x^(p_k) y = Σ_j coef_j · Σ x^(p_k + p_j)
 so   A[k][j] = Σ x^(p_k + p_j),   B[k] = Σ x^(p_k) y,   X = A⁻¹ B.

 Requirements : Python 3.8+  (Tkinter is included with Python on Windows)
                pip install numpy matplotlib
 Run          : python curve_fitting_gui.py
===============================================================================
"""

# Imports. tkinter/ttk build the window; numpy does the arithmetic;
# matplotlib draws the graph and is embedded in the Tkinter window.
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                               NavigationToolbar2Tk)

# =============================================================================
#  PART 1 — NUMERICAL ENGINE (no GUI code here, so it is easy to test/reuse)
# =============================================================================
# Definition of the four models. 'powers' lists the exponent of x in each term
# (for example [0, 1] means a + b·x). The normal equations are built from these powers,
# so adding a model only requires a new entry here.
MODELS = {
    1: {"name": "Straight line",              "eq": "y = a + bx",
        "powers": [0, 1],    "coefs": ["a", "b"]},
    2: {"name": "2nd order (through origin)", "eq": "y = ax + bx²",
        "powers": [1, 2],    "coefs": ["a", "b"]},
    3: {"name": "2nd order polynomial",       "eq": "y = a + bx + cx²",
        "powers": [0, 1, 2], "coefs": ["a", "b", "c"]},
    4: {"name": "3rd order (through origin)", "eq": "y = ax + bx² + cx³",
        "powers": [1, 2, 3], "coefs": ["a", "b", "c"]},
}
# Minimum number of data points required by the assignment (item 1).
MIN_POINTS = 5
# Lookup table that turns digits into superscript characters for
# printing powers such as x².
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")      # superscript digits
# Student details shown on the right of the title bar.
STUDENT = "Hassnain Khan  •  01-132232-018"
COURSE = "Numerical Analysis Lab (GSL-321)"
# Built-in sample dataset used by the 'Sample Data' button.
SAMPLE_DATA = [(1, 2.1), (2, 7.7), (3, 13.6), (4, 27.2), (5, 40.9), (6, 61.1)]


def fmt(v, dp=4):
    """Format to dp decimals; avoid printing '-0.0000'."""
    if abs(v) < 0.5 * 10 ** (-dp):
        v = 0.0
    return f"{v:.{dp}f}"


def fmt_short(v):
    """Compact format for very large numbers."""
    return f"{v:.4e}" if abs(v) >= 1e9 else fmt(v)


def xpow(p):
    """'', 'x', 'x²', 'x³' ..."""
    if p == 0:
        return ""
    return "x" if p == 1 else "x" + str(p).translate(SUP)


def sum_label(p, with_y=False):
    """Symbolic summation name: n, Σx, Σx², Σy, Σxy, Σx²y ..."""
    if p == 0:
        return "Σy" if with_y else "n"
    return "Σ" + xpow(p) + ("y" if with_y else "")


def validate(x, y):
    """Validate the dataset as a whole. Returns list of error messages."""
    errors = []
    if len(x) < MIN_POINTS:
        errors.append(f"Only {len(x)} point(s) entered — at least "
                      f"{MIN_POINTS} are required.")
    if len(x) and np.all(x == x[0]):
        errors.append("All x-values are identical — a curve cannot be fitted.")
    return errors


# Computes the summations from the assignment (item 2).
# Σxᵏ for k = 0…6 is needed because the largest power in A is x⁶ (model 4: x³ · x³).
# Σxᵏy for k = 0…3 is needed for the right-hand side B.
# Note that Σx⁰ = n, the number of points.
def summations(x, y):
    """Σxᵏ for k = 0..6 (Σx⁰ = n) and Σxᵏy for k = 0..3."""
    sx = {k: float(np.sum(x ** k)) for k in range(7)}
    sxy = {k: float(np.sum(x ** k * y)) for k in range(4)}
    return sx, sxy


# Forms the normal-equation matrices.
# A[k][j] = Σ x^(p_k + p_j) and B[k] = Σ x^(p_k) · y, where p are the model's powers.
# This is the general form of the equations shown in the report (Section 3).
def build_system(model, sx, sxy):
    """Matrices A and B of the normal equations for the chosen model."""
    p = model["powers"]
    m = len(p)
    A = np.array([[sx[p[k] + p[j]] for j in range(m)] for k in range(m)])
    B = np.array([sxy[p[k]] for k in range(m)])
    return A, B


# Evaluates the fitted polynomial Σ c_j · x^(p_j) at the values xv.
# Works on single numbers and NumPy arrays, so it can draw the curve.
def evaluate(model, X, xv):
    """Evaluate the fitted polynomial at xv."""
    xv = np.asarray(xv, dtype=float)
    return sum(c * xv ** p for c, p in zip(X, model["powers"]))


# Builds the printed polynomial, e.g. 'y = 1.9800 − 1.3621x + 1.8607x²'.
# Each coefficient is rounded to 4 decimal places (assignment item 5). The sign is printed
# as a separate operator so that negative coefficients read naturally.
def poly_string(model, X):
    """e.g.  'y = 1.9800 − 1.3621x + 1.8607x²'  (4 decimal places)."""
    out = []
    for c, p in zip(X, model["powers"]):
        val = float(fmt(c))
        term = f"{abs(val):.4f}{xpow(p)}"
        if not out:
            out.append(("−" if val < 0 else "") + term)
        else:
            out.append(("− " if val < 0 else "+ ") + term)
    return "y = " + " ".join(out)


# Full calculation for one model. Steps:
#   1. summations   2. matrices A and B   3. check that A can be inverted
#   4. solve X = A⁻¹B   5. fitted values and statistics (SSE, R²).
# Raises ValueError if the system is singular, so the GUI can report it.
def fit(model, x, y):
    """
    Full calculation for one model.
    Returns a dict with every intermediate result, or raises ValueError
    if the matrix A is singular.
    """
    # Step 1: summations.
    sx, sxy = summations(x, y)
    # Step 2: the matrices of the normal equations.
    A, B = build_system(model, sx, sxy)
    # Step 3: determinant and condition number of A.
    # det(A) ≈ 0 or a huge cond(A) means A has no reliable inverse (see the report, Section 8).
    det = float(np.linalg.det(A))
    cond = float(np.linalg.cond(A))
    # Refuse to solve if A is singular or numerically unreliable.
    # This happens, for example, when models 2 and 4 are given only x = 0 values.
    if abs(det) < 1e-12 or not np.isfinite(cond) or cond > 1e15:
        raise ValueError(
            f"Matrix A is singular (det(A) = {det:.3e}).\n\n"
            f"The data does not contain enough distinct x-values "
            f"(non-zero x-values for through-origin models) to determine "
            f"the {len(model['powers'])} unknowns of  {model['eq']}.")
    # Step 4: solve the system. X = A⁻¹B gives [a, b, c] (assignment item 4).
    A_inv = np.linalg.inv(A)
    X = A_inv @ B
    # Step 5: fitted value at each data point, and the statistics that
    # describe how well the curve matches the data.
    y_hat = evaluate(model, X, x)
    # Sum of squared errors: the quantity that least squares minimises.
    sse = float(np.sum((y - y_hat) ** 2))
    # Total variation of y about its mean.
    sst = float(np.sum((y - y.mean()) ** 2))
    # Coefficient of determination: the fraction of the variation in y explained by the curve
    # (1 = perfect fit).
    r2 = 1 - sse / sst if sst > 0 else float("nan")
    return dict(model=model, sx=sx, sxy=sxy, A=A, B=B, det=det, cond=cond,
                A_inv=A_inv, X=X, y_hat=y_hat, sse=sse, r2=r2,
                poly=poly_string(model, X))


def matrix_text(name, M):
    """Return a matrix (or column vector) drawn with bracket characters."""
    M = np.atleast_2d(M)
    if M.shape[0] == 1:
        M = M.T
    rows, cols = M.shape
    w = max(len(fmt_short(v)) for v in M.flatten()) + 2
    lines = []
    for r in range(rows):
        if rows == 1:
            l, rr = "[", "]"
        else:
            l = "┌" if r == 0 else ("└" if r == rows - 1 else "│")
            rr = "┐" if r == 0 else ("┘" if r == rows - 1 else "│")
        pre = f"{name} = " if r == (rows - 1) // 2 else " " * (len(name) + 3)
        body = "".join(f"{fmt_short(M[r, j]):>{w}}" for j in range(cols))
        lines.append(f"  {pre}{l}{body} {rr}")
    return "\n".join(lines)


# =============================================================================
#  PART 2 — GUI
# =============================================================================
# Colours and fonts used throughout the window.
# Fonts are chosen per operating system so the window looks neat everywhere.
import sys
if sys.platform.startswith("win"):
    UI_FONT, MONO_FONT = "Segoe UI", "Consolas"
elif sys.platform == "darwin":
    UI_FONT, MONO_FONT = "Helvetica Neue", "Menlo"
else:
    UI_FONT, MONO_FONT = "Inter", "DejaVu Sans Mono"
MONO = (MONO_FONT, 11)
# Teal-and-slate theme.
COLORS = {"bg": "#eef3f2",          # window background (soft grey-green)
          "panel": "#ffffff",       # text boxes and tables
          "header": "#1e293b",      # dark slate title bar
          "accent": "#0f766e",      # teal: buttons, headings, selected tab
          "accent_dark": "#115e59", # teal when the mouse is over a button
          "accent_light": "#ccfbf1",# light teal highlight (totals row)
          "sub": "#5eead4",         # subtitle text in the title bar
          "ok": "#15803d", "err": "#b91c1c", "bad_entry": "#fee2e2",
          "points": "#ea580c",      # orange data points on the graph
          "curve": "#0f766e"}       # teal best-fit curve


# The main window. The class is a Tk root window; all widgets are created in __init__
# and the calculation methods below are triggered by the buttons.
class CurveFitApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Curve-Fitting Calculator — Run-Time Polynomial Selection")
        self.geometry("1280x740")
        self.minsize(1000, 640)
        self.configure(bg=COLORS["bg"])

        # One entry per data row: (x box, y box, row-number label).
        self.rows = []                 # list of (x_entry, y_entry, label)
        # Holds the model chosen in the drop-down list (1–4). Default: model 3.
        self.model_var = tk.IntVar(value=3)
        # Option: draw the error (residual) of each point on the graph.
        self.show_resid = tk.BooleanVar(value=False)
        self.last_x = self.last_y = None

        # Build the window: theme, header, left panel (data and model choice),
        # right panel (result tabs and graph) and the status bar.
        self._style()
        self._build_header()
        body = ttk.Frame(self, padding=8)
        body.pack(fill="both", expand=True)
        self._build_left(body)
        self._build_right(body)
        self._build_status()

        for _ in range(MIN_POINTS):
            self.add_row()

    # ------------------------------------------------------------------ style
    def _style(self):
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", background=COLORS["bg"], font=(UI_FONT, 10))
        s.configure("TFrame", background=COLORS["bg"])
        s.configure("TLabelframe", background=COLORS["bg"],
                    bordercolor="#b6d4cf")
        s.configure("TLabelframe.Label", background=COLORS["bg"],
                    foreground=COLORS["accent"], font=(UI_FONT, 10, "bold"))
        s.configure("TRadiobutton", background=COLORS["bg"])
        s.map("TRadiobutton", indicatorcolor=[("selected", COLORS["accent"])])
        s.configure("TButton", padding=5, background="#ffffff",
                    bordercolor="#b6d4cf")
        s.map("TButton", background=[("active", COLORS["accent_light"])])
        s.configure("Accent.TButton", font=(UI_FONT, 11, "bold"),
                    foreground="white", background=COLORS["accent"], padding=8)
        s.map("Accent.TButton", background=[("active", COLORS["accent_dark"])])
        s.configure("Treeview", font=MONO, rowheight=24,
                    fieldbackground=COLORS["panel"])
        s.configure("Treeview.Heading", font=(UI_FONT, 10, "bold"),
                    background=COLORS["accent"], foreground="white")
        s.map("Treeview.Heading", background=[("active", COLORS["accent_dark"])])
        s.configure("TNotebook", background=COLORS["bg"])
        s.configure("TNotebook.Tab", padding=(12, 6), font=(UI_FONT, 10),
                    background="#d7e7e4")
        s.map("TNotebook.Tab",
              background=[("selected", COLORS["accent"])],
              foreground=[("selected", "white")])

    def _build_header(self):
        h = tk.Frame(self, bg=COLORS["header"])
        h.pack(fill="x")
        info = tk.Frame(h, bg=COLORS["header"])
        info.pack(side="right", padx=16)
        tk.Label(info, text=COURSE, bg=COLORS["header"], fg="#cbd5e1",
                 font=(UI_FONT, 10)).pack(anchor="e", pady=(12, 0))
        tk.Label(info, text=STUDENT, bg=COLORS["header"], fg="white",
                 font=(UI_FONT, 11, "bold")).pack(anchor="e")
        tk.Label(h, text="Curve-Fitting Calculator with Run-Time Polynomial Selection",
                 bg=COLORS["header"], fg="white",
                 font=(UI_FONT, 16, "bold")).pack(anchor="w", padx=14, pady=(10, 0))
        tk.Label(h, text="Method of Least Squares  •  Normal Equations  •  "
                         "Matrix Solution  [a b c]ᵀ = A⁻¹B",
                 bg=COLORS["header"], fg=COLORS["sub"],
                 font=(UI_FONT, 10)).pack(anchor="w", padx=14, pady=(0, 10))
        tk.Frame(self, bg=COLORS["accent"], height=4).pack(fill="x")

    # ------------------------------------------------------------- left panel
    def _build_left(self, parent):
        left = ttk.Frame(parent, width=340)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)

        # ---- step 1: model selector (drop-down list, chosen at run time)
        sel = ttk.LabelFrame(left, text=" 1. Choose Polynomial Model ", padding=8)
        sel.pack(side="top", fill="x")
        self.model_names = [f"Model {k}:   {m['eq']}" for k, m in MODELS.items()]
        self.model_box = ttk.Combobox(sel, values=self.model_names, state="readonly",
                                      font=(UI_FONT, 11))
        self.model_box.pack(fill="x")
        self.model_box.bind("<<ComboboxSelected>>",
                            lambda e: self.model_var.set(self.model_box.current() + 1))
        # Short description of the chosen model: its name and the size of A.
        self.model_info = ttk.Label(sel, foreground="#475569", font=(UI_FONT, 9))
        self.model_info.pack(anchor="w", pady=(5, 0))
        self.model_var.trace_add("write", lambda *a: self._model_changed())
        self._model_changed()

        # ---- step 2: data table
        data = ttk.LabelFrame(left, text=f" 2. Enter Data Points (min {MIN_POINTS}) ",
                              padding=6)

        hdr = ttk.Frame(data)
        hdr.pack(fill="x")
        for txt, w in (("#", 4), ("x", 13), ("y", 13)):
            ttk.Label(hdr, text=txt, width=w, anchor="center",
                      font=(UI_FONT, 10, "bold")).pack(side="left", padx=2)

        wrap = ttk.Frame(data)
        wrap.pack(fill="both", expand=True)
        # Scrollable area that holds the data rows, so long datasets fit on screen.
        self.canvas = tk.Canvas(wrap, bg=COLORS["panel"], highlightthickness=0,
                                height=120, width=300)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.canvas.yview)
        self.rows_frame = tk.Frame(self.canvas, bg=COLORS["panel"])
        self.rows_frame.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.rows_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # Live count of the points typed so far.
        self.count_lbl = ttk.Label(data, font=(UI_FONT, 9), foreground="#475569")
        self.count_lbl.pack(anchor="w", pady=(4, 0))

        btns = ttk.Frame(data)
        btns.pack(fill="x", pady=(4, 0))
        ttk.Button(btns, text="＋ Add Point", command=self.add_row).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(btns, text="－ Remove Point", command=self.remove_row).pack(side="left", expand=True, fill="x", padx=1)
        btns2 = ttk.Frame(data)
        btns2.pack(fill="x", pady=(3, 0))
        ttk.Button(btns2, text="Sample Data", command=self.load_sample).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(btns2, text="Reset Table", command=self.clear_all).pack(side="left", expand=True, fill="x", padx=1)

        # ---- step 3: actions and options
        act = ttk.LabelFrame(left, text=" 3. Calculate & Output ", padding=6)
        act.pack(side="bottom", fill="x", pady=(8, 0))
        data.pack(side="top", fill="both", expand=True, pady=(8, 0))
        ttk.Button(act, text="▶  Calculate Best Fit", style="Accent.TButton",
                   command=self.calculate).pack(fill="x")
        ttk.Button(act, text="Compare All 4 Models",
                   command=self.compare_all).pack(fill="x", pady=(5, 0))
        row = ttk.Frame(act)
        row.pack(fill="x", pady=(5, 0))
        ttk.Button(row, text="Save Graph", command=self.save_graph).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(row, text="Export Report", command=self.export_report).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Checkbutton(act, text="Show errors (residuals) on graph",
                        variable=self.show_resid,
                        command=self._redraw).pack(anchor="w", pady=(6, 0))
        ttk.Label(act, text="Shortcut:  Ctrl + Enter  =  Calculate",
                  font=(UI_FONT, 9), foreground="#64748b").pack(anchor="w", pady=(2, 0))
        self.bind_all("<Control-Return>", lambda e: self.calculate())

    # Keeps the drop-down list and the description in step with model_var.
    def _model_changed(self):
        k = self.model_var.get()
        m = MODELS[k]
        self.model_box.current(k - 1)
        n = len(m["powers"])
        self.model_info.configure(
            text=f"{m['name']}  •  {n} unknowns  •  matrix A is {n}×{n}")

    # Updates the 'points entered' counter under the data table.
    def _update_count(self, *_):
        filled = sum(1 for ex, ey, _ in self.rows if ex.get().strip() and ey.get().strip())
        ok = filled >= MIN_POINTS
        self.count_lbl.configure(
            text=f"Points entered: {filled}" + ("  ✔" if ok else f"   (need {MIN_POINTS - filled} more)"),
            foreground=COLORS["ok"] if ok else "#475569")

    # Redraws the graph when the residual option is switched on or off.
    def _redraw(self):
        if self.last_x is not None and getattr(self, "compare_results", None) is None:
            self.plot_single(self.last_x, self.last_y, self.last_result)

    # ------------------------------------------------------------ right panel
    # Right-hand side: a notebook with one tab per calculation step, plus the graph.
    def _build_right(self, parent):
        self.nb = ttk.Notebook(parent)
        self.nb.pack(side="left", fill="both", expand=True)

        # Tab 1: dataset verification.
        self.txt_dataset = self._text_tab("1. Dataset")

        # Summations tab: two Treeviews
        f = ttk.Frame(self.nb, padding=6)
        self.nb.add(f, text="2. Summations")
        ttk.Label(f, text="Working table", font=(UI_FONT, 10, "bold")).pack(anchor="w")
        cols = ["i", "x", "y", "x²", "x³", "x⁴", "x⁵", "x⁶", "xy", "x²y", "x³y"]
        tw = ttk.Frame(f)
        tw.pack(fill="both", expand=True)
        # Working table (assignment item 2): one row per point, then a totals row.
        self.tree_work = ttk.Treeview(tw, columns=cols, show="headings", height=8)
        for c in cols:
            self.tree_work.heading(c, text=c)
            self.tree_work.column(c, width=40 if c == "i" else 92, anchor="e")
        xs = ttk.Scrollbar(tw, orient="horizontal", command=self.tree_work.xview)
        ys = ttk.Scrollbar(tw, orient="vertical", command=self.tree_work.yview)
        self.tree_work.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        self.tree_work.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        tw.rowconfigure(0, weight=1)
        tw.columnconfigure(0, weight=1)
        self.tree_work.tag_configure("total", background=COLORS["accent_light"],
                                     font=(MONO_FONT, 11, "bold"))

        ttk.Label(f, text="Summary of summations",
                  font=(UI_FONT, 10, "bold")).pack(anchor="w", pady=(10, 0))
        # Summary table: n and every summation, as a two-column list.
        self.tree_sum = ttk.Treeview(f, columns=("s", "v"), show="headings", height=11)
        self.tree_sum.heading("s", text="Summation")
        self.tree_sum.heading("v", text="Value")
        self.tree_sum.column("s", width=140, anchor="center")
        self.tree_sum.column("v", width=220, anchor="e")
        self.tree_sum.pack(anchor="w")

        self.txt_normal = self._text_tab("3. Normal Equations")
        self.txt_matrix = self._text_tab("4. Matrix Method")
        self.txt_result = self._text_tab("5. Final Polynomial")

        # Graph tab
        g = ttk.Frame(self.nb, padding=4)
        self.nb.add(g, text="6. Graph")
        self.fig = Figure(figsize=(8, 5.5), dpi=100, facecolor=COLORS["panel"])
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#f8fbfa")
        self.canvas_fig = FigureCanvasTkAgg(self.fig, master=g)
        NavigationToolbar2Tk(self.canvas_fig, g).update()
        self.canvas_fig.get_tk_widget().pack(fill="both", expand=True)
        self._empty_plot()

        self._set_text(self.txt_dataset,
                       "1. Choose a polynomial model from the drop-down list.\n"
                       "2. Enter at least 5 (x, y) points (or click 'Sample Data').\n"
                       "3. Press 'Calculate Best Fit'  (or Ctrl + Enter).\n\n"
                       "Every step of the calculation will appear in these tabs.")

    # Creates a notebook tab containing a read-only, scrollable text box.
    # The tags h, ok, err, warn and big colour headings, results and warnings.
    def _text_tab(self, title):
        f = ttk.Frame(self.nb, padding=4)
        self.nb.add(f, text=title)
        t = tk.Text(f, font=MONO, wrap="none", bg=COLORS["panel"],
                    fg="#1f2937", relief="flat", padx=10, pady=8,
                    highlightthickness=1, highlightbackground="#b6d4cf")
        ys = ttk.Scrollbar(f, orient="vertical", command=t.yview)
        xs = ttk.Scrollbar(f, orient="horizontal", command=t.xview)
        t.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        t.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        f.rowconfigure(0, weight=1)
        f.columnconfigure(0, weight=1)
        t.tag_configure("h", font=(MONO_FONT, 12, "bold"), foreground=COLORS["accent"])
        t.tag_configure("ok", font=(MONO_FONT, 12, "bold"), foreground=COLORS["ok"])
        t.tag_configure("err", font=(MONO_FONT, 12, "bold"), foreground=COLORS["err"])
        t.tag_configure("big", font=(MONO_FONT, 15, "bold"), foreground=COLORS["header"],
                        background=COLORS["accent_light"])
        t.configure(state="disabled")
        return t

    # Status bar at the bottom: shows the outcome of the last action.
    def _build_status(self):
        self.status = tk.Label(self, text="Ready.", anchor="w", bg="#dde7e5",
                               font=(UI_FONT, 10), padx=10, pady=4)
        self.status.pack(fill="x", side="bottom")

    # ----------------------------------------------------------- text helpers
    def _set_text(self, widget, content=None):
        """Clear a text widget, optionally writing plain content."""
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        if content:
            widget.insert("end", content)
        widget.configure(state="disabled")

    def _write(self, widget, text, tag=None):
        widget.configure(state="normal")
        widget.insert("end", text, tag)
        widget.configure(state="disabled")

    def _set_status(self, text, kind="info"):
        color = {"info": "#dde7e5", "ok": "#d1fae5", "err": "#fee2e2"}[kind]
        self.status.configure(text=text, bg=color)

    # -------------------------------------------------------- data-row logic
    # Adds one row of entry boxes.
    # Pressing Enter in x moves to y; Enter in y moves to the next row, creating one if needed.
    def add_row(self, xv="", yv=""):
        i = len(self.rows)
        lbl = tk.Label(self.rows_frame, text=str(i + 1), width=4,
                       bg=COLORS["panel"], font=(UI_FONT, 10))
        ex = tk.Entry(self.rows_frame, width=13, font=MONO, justify="right",
                      relief="solid", bd=1, highlightcolor=COLORS["accent"])
        ey = tk.Entry(self.rows_frame, width=13, font=MONO, justify="right",
                      relief="solid", bd=1, highlightcolor=COLORS["accent"])
        lbl.grid(row=i, column=0, padx=2, pady=2)
        ex.grid(row=i, column=1, padx=2, pady=2)
        ey.grid(row=i, column=2, padx=2, pady=2)
        ex.insert(0, str(xv))
        ey.insert(0, str(yv))
        # Enter key moves to next field for fast typing
        ex.bind("<Return>", lambda e: ey.focus_set())
        for w in (ex, ey):
            w.bind("<KeyRelease>", self._update_count)
        ey.bind("<Return>", lambda e, idx=i: self._next_row(idx))
        self.rows.append((ex, ey, lbl))
        self.canvas.update_idletasks()
        self.canvas.yview_moveto(1.0)
        self._update_count()

    def _next_row(self, idx):
        if idx + 1 >= len(self.rows):
            self.add_row()
        self.rows[idx + 1][0].focus_set()

    def remove_row(self):
        if len(self.rows) <= MIN_POINTS:
            messagebox.showinfo("Minimum rows",
                                f"At least {MIN_POINTS} data points are required.")
            return
        for w in self.rows.pop():
            w.destroy()
        self._update_count()

    def load_sample(self):
        self.clear_all(keep_rows=False)
        for xv, yv in SAMPLE_DATA:
            self.add_row(xv, yv)
        self._set_status("Sample data loaded. Choose a model and press Calculate.")

    def clear_all(self, keep_rows=True):
        for r in self.rows:
            for w in r:
                w.destroy()
        self.rows = []
        if keep_rows:
            for _ in range(MIN_POINTS):
                self.add_row()
        self._update_count()
        self._set_status("Table reset.")

    # Reads every row. Rows that are completely blank are ignored.
    # Any box that is empty or not a number is outlined in red and listed as an error.
    def read_data(self):
        """
        Read all entry boxes. Empty or non-numeric fields are highlighted
        in red. Completely empty rows at the end are ignored.
        Returns (x, y) arrays, or None if any field is invalid.
        """
        # drop fully-empty trailing rows from consideration
        filled = [r for r in self.rows
                  if r[0].get().strip() or r[1].get().strip()]
        bad = []
        xs, ys = [], []
        for ex, ey, _ in self.rows:
            ex.configure(bg="white")
            ey.configure(bg="white")
        for n, (ex, ey, _) in enumerate(filled, start=1):
            for entry, store, name in ((ex, xs, "x"), (ey, ys, "y")):
                txt = entry.get().strip()
                try:
                    if txt == "":
                        raise ValueError("empty")
                    v = float(txt)
                    if not np.isfinite(v):
                        raise ValueError("not finite")
                    store.append(v)
                except ValueError:
                    entry.configure(bg=COLORS["bad_entry"])
                    reason = "empty" if txt == "" else f"'{txt}' is not a number"
                    bad.append(f"Point {n}, {name}: {reason}")
        return np.array(xs), np.array(ys), bad

    # ------------------------------------------------------ dataset (tab 1)
    # Runs the input checks required by assignment item 1 and writes the result to tab 1.
    # Returns (x, y) if the data is valid, otherwise None.
    def verify_dataset(self):
        """Run all input checks and write tab 1. Returns (x, y) or None."""
        x, y, bad = self.read_data()
        t = self.txt_dataset
        self._set_text(t)
        self._write(t, "STEP 1 : DATASET VERIFICATION\n", "h")
        self._write(t, "─" * 46 + "\n")
        if len(x) and not bad:
            self._write(t, f"{'i':>4} │ {'x':>14} │ {'y':>14}\n")
            self._write(t, "─" * 46 + "\n")
            for i, (a, b) in enumerate(zip(x, y), 1):
                self._write(t, f"{i:>4} │ {fmt(a):>14} │ {fmt(b):>14}\n")
            self._write(t, "─" * 46 + "\n\n")

        errors = bad + ([] if bad else validate(x, y))
        self._write(t, "Checks performed:\n")
        # The three checks shown to the user.
        checks = [
            ("No field is left empty / non-numeric", not bad),
            (f"At least {MIN_POINTS} data points", len(x) >= MIN_POINTS and not bad),
            ("x-values are not all identical",
             bool(len(x)) and not bad and not np.all(x == x[0])),
        ]
        for idx, (name, ok) in enumerate(checks):
            if bad and idx > 0:                       # skipped until fields are fixed
                self._write(t, f"  –  {name}  (not checked)\n")
            else:
                self._write(t, f"  {'✔' if ok else '✘'}  {name}\n", "ok" if ok else "err")

        if errors:
            self._write(t, "\n✘ INVALID DATASET\n", "err")
            for e in errors:
                self._write(t, f"   • {e}\n")
            self._set_status("Invalid dataset — fix the highlighted fields.", "err")
            self.nb.select(0)
            messagebox.showerror("Invalid dataset", "\n".join(errors))
            return None

        distinct = len(np.unique(x))
        self._write(t, f"\n✔ VALID DATASET CONFIRMED\n", "ok")
        self._write(t, f"   n = {len(x)} points, {distinct} distinct x-values.\n")
        if distinct < len(x):
            self._write(t, "   (Repeated x-values are allowed in least squares.)\n")
        return x, y

    # ------------------------------------------------------ main calculation
    # Runs the complete calculation for the selected model and updates every tab and the graph.
    def calculate(self):
        data = self.verify_dataset()
        if data is None:
            return
        x, y = data
        # Model chosen by the user.
        model = MODELS[self.model_var.get()]
        try:
            r = fit(model, x, y)
        except ValueError as e:
            self._set_status("Cannot solve: matrix A is singular.", "err")
            messagebox.showerror("Singular matrix", str(e))
            return
        self.last_x, self.last_y, self.last_result = x, y, r
        self.compare_results = None

        # Fill tabs 2–5 with the results and draw the graph (tab 6).
        self.show_summations(x, y, r["sx"], r["sxy"])
        self.show_normal_equations(r)
        self.show_matrix(r)
        self.show_result(x, y, r)
        self.plot_single(x, y, r)
        self.nb.select(5)
        self._set_status(f"✔ Valid dataset ({len(x)} points).   "
                         f"Result: {r['poly']}     R² = {fmt(r['r2'])}", "ok")

    # ---------------------------------------------------------- tab 2
    # Fills the working table and the summary table (tab 2).
    def show_summations(self, x, y, sx, sxy):
        self.tree_work.delete(*self.tree_work.get_children())
        cols = [x, y, x**2, x**3, x**4, x**5, x**6, x*y, x**2*y, x**3*y]
        for i in range(len(x)):
            self.tree_work.insert("", "end",
                                  values=[i + 1] + [fmt_short(c[i]) for c in cols])
        self.tree_work.insert("", "end", tags=("total",),
                              values=["Σ"] + [fmt_short(np.sum(c)) for c in cols])

        self.tree_sum.delete(*self.tree_sum.get_children())
        self.tree_sum.insert("", "end", values=("n", int(sx[0])))
        for k in range(1, 7):
            self.tree_sum.insert("", "end", values=(sum_label(k), fmt(sx[k])))
        for k in range(4):
            self.tree_sum.insert("", "end", values=(sum_label(k, True), fmt(sxy[k])))

    # ---------------------------------------------------------- tab 3
    # Tab 3: the normal equations, first symbolically, then with the numbers substituted.
    def show_normal_equations(self, r):
        t, m = self.txt_normal, r["model"]
        p, c = m["powers"], m["coefs"]
        k_ = len(p)
        self._set_text(t)
        self._write(t, "STEP 3 : NORMAL EQUATIONS\n", "h")
        self._write(t, "─" * 60 + "\n")
        self._write(t, f"Selected model :  {m['eq']}   ({m['name']})\n\n")
        terms = " + ".join(f"{c[j]}{xpow(p[j])}" for j in range(k_))
        self._write(t, "Least-squares error to minimise:\n")
        self._write(t, f"    E = Σ [ y − ({terms}) ]²\n\n")
        self._write(t, "Setting  " + ",  ".join(f"∂E/∂{ci} = 0" for ci in c) + " :\n\n")

        self._write(t, "(a) Symbolic form\n", "h")
        for k in range(k_):
            rhs = " + ".join(f"{c[j]}·{sum_label(p[k] + p[j])}" for j in range(k_))
            self._write(t, f"    {sum_label(p[k], True):>6} = {rhs}\n")

        self._write(t, "\n(b) Substituting the summations\n", "h")
        A, B = r["A"], r["B"]
        for k in range(k_):
            rhs = " + ".join(f"{fmt_short(A[k, j])}{c[j]}" for j in range(k_))
            self._write(t, f"    {fmt_short(B[k]):>14} = {rhs}\n")

    # ---------------------------------------------------------- tab 4
    # Tab 4: matrices A and B, det(A), the inverse A⁻¹ and the solution X = A⁻¹B.
    # A warning is shown when A is ill-conditioned (cond > 10¹⁰).
    def show_matrix(self, r):
        t, m = self.txt_matrix, r["model"]
        p, c = m["powers"], m["coefs"]
        k_ = len(p)
        self._set_text(t)
        self._write(t, "STEP 4 : MATRIX METHOD     X = A⁻¹ · B\n", "h")
        self._write(t, "─" * 60 + "\n")
        self._write(t, "Matrix form   A · X = B\n\n")
        for k in range(k_):
            row = "  ".join(f"{sum_label(p[k] + p[j]):>5}" for j in range(k_))
            mid = " · " if k == (k_ - 1) // 2 else "   "
            eq = " = " if k == (k_ - 1) // 2 else "   "
            self._write(t, f"    [ {row} ]{mid}[ {c[k]} ]{eq}[ {sum_label(p[k], True):>5} ]\n")

        self._write(t, "\nMatrix A\n", "h")
        self._write(t, matrix_text("A", r["A"]) + "\n")
        self._write(t, "\nMatrix B\n", "h")
        self._write(t, matrix_text("B", r["B"]) + "\n")
        self._write(t, f"\ndet(A) = {fmt_short(r['det'])}     (≠ 0, so A⁻¹ exists)\n")
        if r["cond"] > 1e10:
            self._write(t, f"Warning: A is ill-conditioned (cond = {r['cond']:.2e})\n", "err")
        self._write(t, "\nInverse  A⁻¹\n", "h")
        self._write(t, matrix_text("A⁻¹", r["A_inv"]) + "\n")
        self._write(t, "\nSolution  X = A⁻¹ · B\n", "h")
        self._write(t, matrix_text("X", r["X"]) + "\n\n")
        for name, v in zip(c, r["X"]):
            self._write(t, f"    {name} = {fmt(v)}\n", "ok")

    # ---------------------------------------------------------- tab 5
    # Tab 5: the final polynomial (4 decimals), the fit at each data point,
    # SSE and R².
    def show_result(self, x, y, r):
        t, m = self.txt_result, r["model"]
        self._set_text(t)
        self._write(t, "STEP 5 : FINAL POLYNOMIAL\n", "h")
        self._write(t, "─" * 66 + "\n")
        self._write(t, f"Model : {m['eq']}   ({m['name']})\n\n")
        for name, v in zip(m["coefs"], r["X"]):
            self._write(t, f"    {name} = {fmt(v)}\n")
        self._write(t, "\n")
        self._write(t, f"   {r['poly']}   ", "big")
        self._write(t, "\n\n")
        self._write(t, "Check of the fit at the data points\n", "h")
        self._write(t, f"{'i':>4} │ {'x':>11} │ {'y (data)':>11} │ "
                       f"{'y (fit)':>11} │ {'error':>11}\n")
        self._write(t, "─" * 66 + "\n")
        for i in range(len(x)):
            self._write(t, f"{i + 1:>4} │ {fmt(x[i]):>11} │ {fmt(y[i]):>11} │ "
                           f"{fmt(r['y_hat'][i]):>11} │ {fmt(y[i] - r['y_hat'][i]):>11}\n")
        self._write(t, "─" * 66 + "\n")
        self._write(t, f"Sum of squared errors  SSE = {fmt(r['sse'])}\n")
        self._write(t, f"Coefficient of determination  R² = {fmt(r['r2'])}\n")

    # ---------------------------------------------------------- tab 6
    # Range of x for drawing a smooth curve; extends 10% beyond the data on each side.
    def _x_range(self, x):
        span = (x.max() - x.min()) or 1.0
        return np.linspace(x.min() - 0.1 * span, x.max() + 0.1 * span, 400)

    def _empty_plot(self):
        self.ax.clear()
        self.ax.set_title("Graph will appear here after calculation")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.grid(True, linestyle="--", alpha=0.6)
        self.canvas_fig.draw()

    # Draws the data points and the fitted curve, with labels, title and grid (assignment item 6).
    def plot_single(self, x, y, r):
        xs = self._x_range(x)
        self.ax.clear()
        self.ax.scatter(x, y, color=COLORS["points"], edgecolor="white", s=70,
                        zorder=3, label="Original data points")
        self.ax.plot(xs, evaluate(r["model"], r["X"], xs), color=COLORS["curve"],
                     linewidth=2.4, label=f"Best fit: {r['poly']}")
        # Optional: a dashed line from each point to the curve (the error).
        if self.show_resid.get():
            self.ax.vlines(x, y, r["y_hat"], colors="#64748b", linestyles=":",
                           linewidth=1.5, label="Error (residual)")
        self.ax.set_xlabel("x", fontsize=11)
        self.ax.set_ylabel("y", fontsize=11)
        self.ax.set_title(f"Least-Squares Fit — {r['model']['name']}\n"
                          f"{r['poly']}    (R² = {fmt(r['r2'])})", fontsize=11)
        self.ax.grid(True, linestyle="--", alpha=0.6)
        self.ax.legend()
        self.fig.tight_layout()
        self.canvas_fig.draw()

    # ------------------------------------------------------ compare all
    # Fits all four models. Tabs 2–5 show the working for the selected model, and
    # a table lists the R² and SSE of every model.
    def compare_all(self):
        data = self.verify_dataset()
        if data is None:
            return
        x, y = data
        results, failed = {}, []
        for k, m in MODELS.items():
            try:
                results[k] = fit(m, x, y)
            except ValueError:
                failed.append(k)
        if not results:
            messagebox.showerror("Cannot fit", "No model could be solved for this data.")
            return

        # Show full working for the currently selected model in tabs 2–5
        sel = self.model_var.get()
        main = results.get(sel, next(iter(results.values())))
        self.last_x, self.last_y, self.last_result = x, y, main
        self.compare_results = results
        self.show_summations(x, y, main["sx"], main["sxy"])
        self.show_normal_equations(main)
        self.show_matrix(main)
        self.show_result(x, y, main)

        # Append comparison table to result tab
        t = self.txt_result
        self._write(t, "\n\nCOMPARISON OF ALL MODELS\n", "h")
        self._write(t, f"{'Model':<7}{'Polynomial':<44}{'R²':>9}{'SSE':>14}\n")
        self._write(t, "─" * 74 + "\n")
        for k, r in results.items():
            self._write(t, f"{k:<7}{r['poly']:<44}{fmt(r['r2']):>9}{fmt(r['sse']):>14}\n")
        for k in failed:
            self._write(t, f"{k:<7}{MODELS[k]['eq']:<44}  (singular — not solvable)\n")
        # Best model = highest R². Note: plain R² always rises when a term is added,
        # so this favours the cubic. Adjusted R² is the fairer criterion (report, Section 9).
        best = max(results, key=lambda k: results[k]["r2"])
        self._write(t, f"\nBest fit (highest R²): Model {best}   {results[best]['poly']}\n", "ok")

        # Plot all
        xs = self._x_range(x)
        self.ax.clear()
        self.ax.scatter(x, y, color="black", s=55, zorder=4, label="Original data points")
        for k, r in results.items():
            self.ax.plot(xs, evaluate(r["model"], r["X"], xs), linewidth=2,
                         label=f"Model {k}: {r['poly']}  (R²={fmt(r['r2'])})")
        self.ax.set_xlabel("x", fontsize=11)
        self.ax.set_ylabel("y", fontsize=11)
        self.ax.set_title("Comparison of All Least-Squares Models", fontsize=11)
        self.ax.grid(True, linestyle="--", alpha=0.6)
        self.ax.legend(fontsize=8)
        self.fig.tight_layout()
        self.canvas_fig.draw()
        self.nb.select(5)
        self._set_status(f"Compared {len(results)} models.  Best: Model {best}  "
                         f"{results[best]['poly']}  (R² = {fmt(results[best]['r2'])})", "ok")

    # ------------------------------------------------------ save / export
    # Saves the current figure as an image file.
    def save_graph(self):
        if self.last_x is None:
            messagebox.showinfo("No graph", "Calculate a fit first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", initialfile="curve_fit_graph.png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf")])
        if path:
            self.fig.savefig(path, dpi=150)
            self._set_status(f"Graph saved to {path}", "ok")

    # Writes the text of all result tabs to a .txt file.
    def export_report(self):
        """Save the text of all tabs into one .txt file (useful for the report)."""
        if self.last_x is None:
            messagebox.showinfo("Nothing to export", "Calculate a fit first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt", initialfile="curve_fit_report.txt",
            filetypes=[("Text file", "*.txt")])
        if not path:
            return
        r = self.last_result
        sx, sxy = r["sx"], r["sxy"]
        parts = [self.txt_dataset.get("1.0", "end"),
                 "STEP 2 : SUMMATIONS\n" + "─" * 40 + "\n" +
                 f"{'n':<8}{int(sx[0]):>20}\n" +
                 "".join(f"{sum_label(k):<8}{fmt(sx[k]):>20}\n" for k in range(1, 7)) +
                 "".join(f"{sum_label(k, True):<8}{fmt(sxy[k]):>20}\n" for k in range(4)),
                 self.txt_normal.get("1.0", "end"),
                 self.txt_matrix.get("1.0", "end"),
                 self.txt_result.get("1.0", "end")]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(("\n" + "=" * 70 + "\n\n").join(parts))
        self._set_status(f"Report exported to {path}", "ok")


# =============================================================================
# Start the application only when this file is run directly
# (python curve_fitting_gui.py), not when it is imported by another program.
if __name__ == "__main__":
    app = CurveFitApp()
    app.mainloop()