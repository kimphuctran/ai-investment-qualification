# General bounded contribution equilibrium

This directory adds a reference solver for the contribution equilibrium with
both lower and upper effort bounds. It does not replace the frozen solver used
to generate the original manuscript's results.

`rank_one_equilibrium.py` solves the strictly convex quadratic problem

    min 0.5 delta e'e + 0.5 q (sum e)^2 - h'e, subject to 0 <= e <= caps,

for delta > 0, q >= 0 and heterogeneous nonnegative caps. When q is positive,
the aggregate effort equation has at most 2N breakpoints. Sorting these points
and sweeping the affine pieces gives O(N log N) operations and O(N) storage.
The implementation uses ordinary floating-point input and extended-precision
accumulators, so this complexity statement is not a claim of interval-certified
numerical arithmetic. When q=0, componentwise clipping solves the problem.

Run the independent verification with:

    python check_equilibrium.py

It compares the general solver to an independent enumeration of all active
faces, which solves dense linear systems for free coordinates. It also checks
agreement with the unchanged reference `fund_core.py` within the latter's
declared domain. All three-cohort states reachable from the original x=(1,1,1)
initialisation and all eligible direct/matched/no-award combinations are covered
under both contribution parameter regimes. Review and no award are identical
for the contribution game. The EU27 comparison samples 1,024 combinations and
is not an exhaustive enumeration of EU27 states. The latter sampled portfolios
can exceed the operational slot budget: this is harmless for verifying the
contribution subproblem and gives a wider mathematical check than feasible
allocations alone.

The frozen fast solver's `Config.validate` rules out an active positive upper
effort bound. Its documentation and results should not be read as implementing
the general box-constrained case. The new reference solver implements that
case; 89 of its 181 independent oracle cases have at least one active positive
upper bound. `validation.json` records numerical errors and coverage.

`terminal_capacity.py` separately enumerates all review subsets in a final-
period recovery state. It demonstrates strictly positive optimal net value for
a paid capacity expansion in an admissible state. This is an analytical example
verified by finite enumeration, not an EU27 parameter estimate or a claim that
the rollout policy attains the optimum in the EU27 extension. Run:

    python terminal_capacity.py

Dependencies: Python 3 and NumPy. No optimiser or LaTeX installation is needed
for these checks. The local `reference/fund_core.py` is an unchanged copy of the
original EU27 core; its hash is recorded in `provenance.json`.
