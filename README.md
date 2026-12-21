Gauss Circle Conjecture Explorer

An interactive experimental number theory workstation in Python for exploring the Gauss Circle Problem—counting integer lattice points N(r) inside a circle of radius r and analyzing the error term:
\(E(r)=N(r)-\pi r^{2}\)
Built with a responsive Tkinter interface, 50-digit Decimal precision, and optional scientific acceleration (NumPy, mpmath, and SymPy) with automatic pure-Python fallbacks so it runs out of the box with zero mandatory dependencies.

Features


Main Interactive Plot

• Exact Lattice Counting (\(O(r / \sqrt{2})\)): Exploits 8-fold octant symmetry and integer square roots (math.isqrt or vectorized numpy.isqrt) to evaluate N(r) up to r = 10⁶+ without floating-point drift.
• 50-Digit Decimal Subtraction: Eliminates catastrophic floating-point cancellation when subtracting π r² at large radii (r ~ 10⁶).
• Analytic Overlays & Scaling Modes:
	• Toggleable Sawtooth E(r), Rolling Upper/Lower Envelopes, Hardy–Voronoi Bessel J₁ Series, and \(\pm \sqrt{r}\) Reference Bounds.
	• Switch Y-axis scaling between Raw E(r), \(E(r)/\sqrt{r}\), and Hardy–Landau \(E(r) / \left(r^{1/2}(\log r)^{1/4}\right)\).
• Live Crosshair & Right-Click Locking: Sweep your cursor across any radius to inspect N(r) and E(r) in real time, or right-click to lock/unlock the crosshair on a specific spike.
• CSV Record Scanner: Scans exact jumps at \(r = \sqrt{k}\) and exports top spike records alongside their canonical sum-of-two-squares decompositions x² + y² = k.

Conjecture Lab (Side Panel)

1. Hardy–Voronoi Phase Resonance Dial: Plots the phases \((2\pi r \sqrt{n} - \frac{3\pi}{4}) \bmod 2\pi\) of the leading Bessel J₁ modes on the unit circle and measures constructive vector coherence \(\in [0, 1]\) at extreme spikes.
2. Bleher–Dyson Empirical Distribution: Displays a live histogram of \(E(r)/\sqrt{r}\) with standard deviation, skewness, and excess kurtosis (highlighting its sharp-tailed, non-Gaussian limit density).
3. Zero-Jump Desert Scanner (r₂(k) = 0): Uses a fast bytearray sieve to locate the longest consecutive runs of integers not representable as x² + y², measuring pure parabolic downward drift Δ E = -π Δ k.
4. Epstein Zeta Second-Moment & θ-Exponent Tracker: Tracks the second-moment remainder against \(\zeta_{\mathbb{Z}^2}(s) = 4\zeta(s)L(s, \chi_4)\) and regresses peak amplitudes to estimate the exponent θ in \(E(r) = O(r^\theta)\) (Conjecture: θ = 0.5000; Bourgain–Watt proven bound: θ ≈ 0.6274).

Quick Start


Zero-Dependency Launch (Standard Library Only)

bash
git clone https://github.com/[your-username]/gauss-circle-explorer.git
cd gauss-circle-explorer
python gauss_circle_explorer.py
Use code with caution.

Optional Scientific Acceleration (Recommended)

Install NumPy, mpmath, and SymPy to enable vectorized isqrt octant sums, 50-digit arbitrary-precision Bessel J₁ / Dirichlet \(L(s, \chi_4)\) evaluations, and sub-exponential prime factorization:
bash
pip install -r requirements.txt
python gauss_circle_explorer.py
Use code with caution.

CLI Options

bash
# Run built-in OEIS A000328 & half-integer self-verification tests
python gauss_circle_explorer.py --test

# Launch with a custom maximum radius
python gauss_circle_explorer.py --max-r 2000000

# Export top spike records in [r0, r1] directly to CSV
python gauss_circle_explorer.py --csv 1000 1050
Use code with caution.

Controls


Action	Control
Inspect r & Phase Dial
	Move mouse over plot
Lock / Unlock Crosshair
	Right-click on plot
Pan View
	Left-click + drag (or ◀ / ▶ / Arrow keys)
Zoom In / Out
	Mouse wheel (or + / − buttons)
Reset View
	Press R or click Reset

ControlsExport to Sheets

License

This project is licensed under the MIT License — see the LICENSE file for details.
