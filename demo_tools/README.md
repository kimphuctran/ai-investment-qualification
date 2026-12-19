# Browser data adapter

`build_data.py` exports the qualification-contract study's retained data for a
static interactive companion. It uses only Python's standard library. The
input distribution is software version 2.0.0 at commit
`42f700041305bd524870d06131e3e1e480e416ff` in
<https://github.com/kimphuctran/ai-investment-qualification>.

```bash
python demo_tools/build_data.py --replication-root qualification_contracts --output-dir docs/data
python demo_tools/verify_data.py --replication-root qualification_contracts --data-dir docs/data
```

Run these commands from the repository root. The explicit paths shown above are
also the defaults; each script can therefore be run without path arguments.

The JSON and JavaScript files contain the same object. The JavaScript assigns
`window.RESEARCH_DATA`, allowing the app to work when opened as a local file.
All three CSV downloads are byte-identical copies of the retained source files.
The source metadata records SHA-256 checksums and immutable repository links.

## Browser contract

- `frontiers`: 84 records retaining the CSV field names. Numeric fields are
  numbers and `social_priority_funds_all` is Boolean.
- `recovery`: 27 records, comprising nine periods for each of three contracts.
- `countries`: 27 country observations, adoption percentages and normalized weights.
- `commitment`: model constants, exact-example values and symbolic formulas for
  the two-project illustration.
- `meta`: units, source provenance, grid choices and interpretation.

The source field `theta` is the article's funding-position parameter eta.
It is **not** a probability of commitment. The total budget is
`0.15*K + grant_minimum + theta*(grant_social_priority - grant_minimum)`.
Zero identifies minimum aggregate grants; one identifies the least grant
expenditure compatible with public-service priority. The interface should select
the seven saved positions rather than invent results between them.
The multiplier lambda used internally to order combined public and financing
scores is a different quantity. No lambda value is represented by this slider.

Aligned returns increase with the rank of the exposure weight before adjustment
for review success. Heterogeneous review success also enters the priority scores,
so this pattern can still have a small financing premium at some capacities.

The recovery curves have review capacity three, nine periods, one initial
correlated loss, no subsequent loss and perfect unit-duration reviews. Each
curve has its own total grant and capacity budget. Financial quantities are
model units, and periods are not calendar forecasts.

In the two-project example, select `0 < epsilon < 0.25` for strictly positive
participation surplus. Each beneficiary has surplus epsilon, total grants equal
one, and service is `2.25 - epsilon`. The discretionary upper bound is two even
when portfolio adjustment and correlated entry are allowed. Its service index
has a different scale from the normalized EU27 exposure-weighted outcome.

`verify_data.py` checks exact CSV equality and checksums, complete scenario grids,
financial identities, qualification bounds, monotonicity within each funding
frontier and recovery path, normalized observations, and exact rational
participation identities. It does not rerun or redefine the study's optimization.
