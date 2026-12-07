# Paper vs Polymer: A Cost-Lifecycle Analysis of India's 2026 Currency Transition

## The question this project answers
In July 2026, RBI's currency-printing arm (BRBNMPL) invited global bids to supply
polymer substrate for Rs 10 and Rs 20 notes — India's third attempt at polymer
currency after failed pilots in 2012. This project asks: **under what cost and
durability assumptions does polymer actually become cheaper than paper over a
10-year horizon, and how sensitive is that answer to the ranges RBI/industry have
actually reported?**

## Why this project (not a generic Kaggle dataset)
- Uses real, cited government/industry data — not a pre-cleaned toy dataset
- Models a live, ongoing policy decision (the EOI bid deadline was Aug 18, 2026)
- Forces explicit separation of **verified data** vs. **modeling assumptions** —
  a distinction most junior data projects skip entirely
- Produces a defensible answer under uncertainty (a sensitivity grid), not a
  single false-precision number

## Project structure
```
polymer-note-project/
├── data/
│   ├── sources_and_assumptions.md   <- every number, tagged VERIFIED or ASSUMPTION
│   ├── circulation_fy2024_25.csv    <- verified RBI denomination-wise data
│   ├── replacement_costs.csv        <- verified soiled-note replacement costs
│   ├── tco_summary.csv              <- generated: base-case output
│   └── sensitivity_grid.csv         <- generated: full scenario grid
├── scripts/
│   └── tco_model.py                 <- the analytical engine (pandas-free, pure Python for clarity)
├── dashboard/
│   └── index.html                   <- interactive Chart.js dashboard (open directly in a browser)
└── docs/
    └── README.md                    <- this file
```

## How to run it
```bash
cd scripts
python3 tco_model.py
```
This regenerates `data/tco_summary.csv` and `data/sensitivity_grid.csv`. Then
open `dashboard/index.html` in any browser — no server needed.

## Methodology (be ready to explain this in an interview)
1. **TCO formula**: `TCO = unit_cost × (time_horizon_months / lifespan_months)`
   — i.e., how many times you have to reprint a note to keep one unit of
   currency continuously in circulation over 10 years.
2. **Base case**: uses the midpoint of RBI/industry-reported ranges (45% cost
   premium, 2.75x lifespan multiplier).
3. **Sensitivity grid**: sweeps the *entire reported range* (30–60% cost
   premium × 1.5x–4x lifespan) to show where polymer wins and where it doesn't
   — rather than hiding that uncertainty behind one number.
4. **Costs are normalized**, not absolute rupees, because no official
   per-note manufacturing cost is public. This is a deliberate choice to avoid
   presenting a fabricated absolute cost as fact.

## Key finding (base case)
At the midpoint of reported assumptions, polymer is **~47% cheaper** over a
10-year horizon. But the model also shows polymer *loses* to paper when the
cost premium is at the high end (60%) **and** the lifespan gain is at the low
end (1.5x) — meaning the RBI's cost case depends heavily on hitting the
lifespan claims manufacturers advertise, not just the durability claim alone.

## Honest limitations
- Full historical (1971–2025) denomination-wise circulation data exists on
  RBI's DBIE portal and Dataful.in, but requires free account sign-up for bulk
  export — this version ships with the verified FY2024-25 snapshot only.
- Paper note lifespan (12 months) is an estimate, not an official RBI figure.
- The 4x durability multiplier is a manufacturer (CCL Secure) claim for global
  conditions, not verified for India's climate specifically.
- Import/forex exposure is modeled as a stress-test scenario, not a claim
  about RBI's actual sourcing plans (which haven't been publicly disclosed).

## Resume bullet points (ready to use)
- *"Built an end-to-end cost-lifecycle analytics project evaluating RBI's 2026
  polymer currency transition, using verified public RBI data; modeled 10-year
  TCO break-even scenarios across a 24-combination sensitivity grid."*
- *"Designed and built an interactive Chart.js dashboard translating a live
  national policy decision into a data-driven, uncertainty-aware
  recommendation, with full source-vs-assumption documentation."*

## Next steps to extend this project further
1. Sign up (free) on Dataful.in and RBI's DBIE portal, download the full
   1971–2025 historical series, and drop it into `data/` — the pipeline is
   structured to absorb it without a rebuild.
2. Add a real currency-in-circulation growth forecast (simple linear or
   exponential trend) to project future replacement costs.
3. Add a forex-sensitivity module once/if RBI discloses a sourcing country.
