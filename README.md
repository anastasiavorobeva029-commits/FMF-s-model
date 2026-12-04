# FMF Population Simulation Model

**Agent-based model of Familial Mediterranean Fever (FMF) in the Armenian population, 1950–2125: Mendelian inheritance, disease onset, diagnosis, treatment, and the effect of genetic screening and preimplantation genetic testing (PGT).**

---

## Contents

1. [Overview](#overview)
2. [Project structure](#project-structure)
3. [Installation](#installation)
4. [Running the model](#running-the-model)
5. [Scenarios](#scenarios)
6. [Results](#results)
7. [How the model works](#how-the-model-works)
8. [Calibration and validation](#calibration-and-validation)
9. [Verification and tests](#verification-and-tests)
10. [Metrics: what each column means](#metrics-what-each-column-means)
11. [Sensitivity analysis](#sensitivity-analysis) (see also [Assortative marriage](#assortative-marriage-why-its-effect-is-small-in-armenia))
12. [Two-way analysis: screening coverage × PGT uptake](#two-way-analysis-screening-coverage--pgt-uptake)
13. [Output files](#output-files)
14. [Parameters](#parameters)
15. [Assumptions and limitations](#assumptions-and-limitations)
16. [Using the model from Python](#using-the-model-from-python)

---

## Overview

FMF is an autoinflammatory disease caused by mutations in the *MEFV* gene. It is especially common among Armenians, where M694V is the most frequent pathogenic variant. Because FMF is a genetic disease shaped by family structure, marriage patterns and reproductive decisions, it is modelled agent by agent: every person has their own genotype, family links, clinical course and treatment.

The model starts from the real population of Armenia in 1950 (**1,347,200 agents**), simulates every year up to 2125, and compares three scenarios:

| Scenario | Idea |
|---|---|
| **1. Status quo** | Medicine develops as it did in reality; no genetic screening, no PGT |
| **2. Screening** | Genetic screening of couples from 2010, limited PGT from 2018 |
| **3. Screening + PGT** | Mass screening, wide PGT use, faster social change |

Research questions:
- How much do screening and PGT reduce FMF prevalence over several generations?
- How does assortative (within-group) marriage maintain the frequency of pathogenic alleles?
- What share of patients remains undiagnosed (underdiagnosis), compared with the Ministry of Health registry?
- Which parameters drive the results most (sensitivity analysis)?

---

## Project structure

```text
thesis/
├── src/
│   ├── FMFmodel.py                  # Entry point: runs all scenarios, reports, comparisons, sensitivity analysis
│   ├── ModelParams.py               # ALL model parameters and assumptions; scenario definitions
│   ├── GenerationSimulation.py      # Simulation engine: population, yearly loop, births, statistics, reports
│   ├── Agent.py                     # One person: genotype, onset, diagnosis, treatment, fertility
│   ├── run_optimized.py             # One Monte Carlo run (seeding), light runs, choice of the number of processes
│   ├── SensetivityAnalysis.py       # One-factor-at-a-time sensitivity analysis, tornado diagrams
│   ├── calibration.py               # Grid-search calibration of onset_prob and the diagnosis parameters
│   ├── calibration_params.py        # CalibrationParams: targets, grids, number of runs
│   ├── test_params.py               # Params dataclasses of the checks and analyses
│   ├── verification.py              # Verification and validation tables for the thesis
│   ├── two_way_analysis.py          # Two-way analysis: screening coverage × PGT uptake (heat map)
│   ├── assortativity_analysis.py    # Why assortative marriage has little effect: minority share × assortativity
│   ├── factorial_analysis.py        # 2 × 2 × 2 factorial experiment: direct test of the hypothesis
│   ├── plot_style.py                # Common colours, labels and layout of all figures
│   └── fast_test.py                 # Quick parallel test run with light statistics (optional)
│
├── tests/
│   └── test_verification.py         # Automated verification and validation tests (~2.5 min)
│
├── real_data_validation_scenario.py # Validation against Ministry of Health data (run after FMFmodel.py)
├── preprocessing_data.py            # Preparation of the real data and the underdiagnosis figure
│
├── birth_rate_full_1950_2125.csv    # Crude birth rate by year
├── death_rate_full_1950_2125.csv    # Crude death rate by year
├── fertility_rate_full_1950_2125.csv# Total fertility rate (TFR) by year (used for the fertility report)
├── age_structure_1950.csv           # Age structure of the 1950 population
├── age_fertility_dist.csv           # Age-specific fertility
└── FMF_data2.csv                    # Ministry of Health registry of FMF, 2012–2024
```

Output folders (`scenario_*`, `comparison_*`, `sensitivity_scenario_*`, `results_scenario_*`) are created by the scripts; see [Output files](#output-files).

---

## Installation

Python 3.12. Packages (versions the model was tested with):

```text
numpy 2.4      pandas 3.0      scipy 1.17     matplotlib 3.10
seaborn 0.13   tqdm 4.67       rich 14.3      psutil 7.2      openpyxl 3.1
```

```bash
pip install numpy pandas scipy matplotlib seaborn tqdm rich psutil openpyxl
```

`pytest` is optional: the tests also run as a plain script (see [Verification and tests](#verification-and-tests)).

---

## Running the model

### 1. Simulation (all three scenarios)

From PyCharm: run `src/FMFmodel.py` (use **Run**, not **Debug** — the debugger slows parallel processes down considerably).

From the command line:

```bash
cd thesis/src
python FMFmodel.py                     # scenarios, comparisons, sensitivity analysis
python FMFmodel.py sensitivity         # sensitivity analysis only; scenario results are kept
python FMFmodel.py sensitivity 2 3     # sensitivity analysis for Scenarios 2 and 3 only
```

> ⚠️ On start the full run **deletes** the folders `scenario_1..3`, `sensitivity_scenario_1..3`, `comparison_all_scenarios`, `comparison_results_sc*` in `thesis/`; the `sensitivity` mode deletes only the `sensitivity_scenario_*` folders it recomputes. Copy previous results elsewhere if you need them.

What happens, for each scenario:
1. `num_runs` Monte Carlo runs are executed **in parallel processes**; at the same time the main process runs one *detailed* simulation (seed 0, identical to run #0 of the ensemble) for the text reports.
2. Medians and the spread between runs (2.5–97.5 percentiles; with 3 runs this is effectively min–max) are computed for every year → `yearly_median_1950_2125.csv`. On the plots this band is labelled "размах между прогонами".
3. Text reports are written (calibration, alleles, fertility, screening, PGT, biologics).

Then the three scenarios are compared on common plots, and the sensitivity analysis is run for each scenario.

### 2. Validation against real data

After the simulation, from the `thesis/` folder:

```bash
cd thesis
python real_data_validation_scenario.py
```

### 3. Verification tests and tables

```bash
cd thesis
python tests/test_verification.py        # tests, 50,000 agents × 3 runs, a few minutes
cd src
python verification.py                   # thesis tables, 50,000 agents × 5 runs, ~3 min
```

### 4. Two-way analysis

```bash
cd thesis/src
python two_way_analysis.py               # 50,000 agents × 5 runs per cell, ~30–40 min
python two_way_analysis.py 20000 2       # quick trial (too noisy for conclusions)
```

The settings of these scripts are not inside them: the scale (agents, runs), years, grids, test thresholds and published values for comparison are in `src/test_params.py` (one dataclass per script: `VerificationParams`, `VerificationTestParams`, `TwoWayParams`, `AssortativityParams`, `FactorialParams`); the targets and grids of the calibration are in `src/calibration_params.py` (`CalibrationParams`). They work like `ModelParams`: each script creates one object (e.g. `params = TwoWayParams()`) and passes it to its functions and to the worker processes, so there are no module-level settings, and a changed value (e.g. `TwoWayParams(population=20_000)`) reaches every process. The tests class is not called `TestParams` because pytest would collect it as a test. The model's own parameters stay in `ModelParams.py`. Command-line arguments (agents, runs) override the defaults of the object.

Both scripts show a progress bar with the estimated remaining time. They write to their own folders (`verification/`, `two_way_analysis/`) and do not touch the results of `FMFmodel.py`.

### Run time and memory

Time grows linearly with population size. Approximate figures for 1,347,200 agents:

| Part | Memory per process | Time |
|---|---|---|
| One ensemble run | ~3 GB | ~55 min |
| Detailed run (keeps dead agents for reports) | ~5 GB | ~65 min |
| Three scenarios (ensemble + detailed run) | — | ~3–6 h, depending on free RAM |
| Sensitivity analysis (134,720 agents, 5 runs per value) | — | ~4–5 h |

The population grows from 1.35 million (1950) to ~3.5 million (2050), so memory and time are
determined by the peak population, not by the starting one.

The number of parallel processes is chosen automatically from the number of CPU cores and the **free** memory, so closing other programs before a full run makes it faster.

Settings for a run:

| Where | Setting | Default |
|---|---|---|
| `ModelParams.py` | `initial_population_size` | 1,347,200 |
| `ModelParams.py` | `num_runs` (Monte Carlo runs per scenario) | 3 |
| `FMFmodel.py` | `SENSITIVITY_POPULATION_SIZE` | 134,720 (10 %) |
| `FMFmodel.py` | `SENSITIVITY_TARGET_YEAR` | 2124 |
| `FMFmodel.py` | `SENSITIVITY_RUNS_PER_VALUE` | 5 |

---

## Scenarios

All scenarios are **identical until 2010** (`intervention_start_year`): before that year every scenario uses the historical values of Scenario 1. With the same random seed, the three scenarios produce bit-for-bit identical results up to 2009, so any difference after 2010 is caused by the interventions alone.

| Parameter | Scenario 1 | Scenario 2 | Scenario 3 | Meaning |
|---|---|---|---|---|
| `ethnic_assortativity` | 0.85 | 0.75 | 0.55 | Share of marriages within one's own ethnic group (target value) |
| `use_screening` | no | yes | yes | Genetic screening of couples from 2010 |
| `screening_coverage` | 0 | 0.6 | 0.8 | Share of couples offered screening (once per couple) |
| `screening_efficiency` | 0 | 0.3 | 0.8 | Sensitivity: share of high-risk couples / patients detected |
| `use_pgt` | no | yes | yes | PGT available from 2018 (only to couples detected by screening) |
| `pgt_uptake` | 0 | 0.5 | 0.85 | Share of detected high-risk couples choosing PGT |
| `pgt_efficiency` | 0 | 0.5 | 0.85 | Probability that a PGT cycle succeeds |
| `fertility_recovery` | 0.5 | 0.85 | 0.95 | Share of the disease-related fertility loss removed by effective treatment |
| `bio_access_prob` | 0 | 0.05 | 0.15 | Yearly probability that a resistant patient gets biologics (anti-IL-1) |

The ethnic composition is not a scenario parameter: it starts at 90 % Armenian / 10 % Other in 1950 (`founder_ethnic_distribution`) and then follows from marriages and births, because ethnicity is inherited (see below). Assortativity moves from the historical to the scenario value **gradually over 30 years** after 2010 (`social_transition_years`). Treatment parameters (`fertility_recovery`, `bio_access_prob`) switch in 2010.

---

## Results

Full scale: 1,347,200 agents (the population of Armenia in 1950, scale 1:1) × 3 runs per scenario, run on 2026-12-04 with the parameters after the 2026-12-04 recalibration. Effects are paired by seed (common random numbers): run *k* of Scenario 2 or 3 is compared with run *k* of Scenario 1, averaged over the last 5 years before the given year; the range is over the 3 runs.

**Prevalence of FMF, 0–49 years**

| Year | S1 | S2 vs S1 | S3 vs S1 |
|---|---|---|---|
| 2024 | 0.505 % (target 0.51 %) | — | — |
| 2050 | 0.486 % | −5 % (−4 … −7) | −20 % (−19 … −20) |
| 2070 | 0.484 % | −7 % (−6 … −10) | −40 % (−39 … −41) |
| 2124 | 0.470 % | −7 % (−6 … −9) | −45 % (−45 … −46) |

- In S3 the decline is steepest until ≈ 2068 and then nearly flat: PGT is available from 2018, so by 2068 everybody aged 0–49 was born in the PGT era. The decline follows the replacement of birth cohorts.
- S1 itself declines slowly (0.505 → 0.470 %, −7 % per century): weak selection against patients (lower fertility) and demographic change. The scenario effects are measured against S1 and do not include this trend.
- **M694V homozygous genotype** (share of the population): S3 −25 % by 2050, −55 % by 2070, −60 % by 2124; S2 −4 … −14 %.
- **Prevented births of affected children** (cumulative by 2124, absolute numbers for Armenia): S3 ≈ 12,250 (12,185–12,624), S2 ≈ 1,230.

**Genotypes among patients, 0–49 years, 2124**

| | S1 | S2 | S3 |
|---|---|---|---|
| Heterozygotes | 25.8 % | 28.0 % | **46.0 %** |
| Compound heterozygotes | 58.7 % | 56.7 % | 42.9 % |
| M694V homozygotes | 10.3 % | 10.6 % | 7.4 % |
| Other homozygotes | 5.2 % | 4.8 % | 3.7 % |

PGT selects N/N and N/M embryos, so it prevents disease with two mutations but not disease in heterozygotes. In S3 almost half of the remaining patients are heterozygotes: this is a floor that screening with PGT cannot remove — a limit of the strategy, not of the model.

**Sensitivity analysis, prevalence 0–49 in 2124** (index S, see [Sensitivity analysis](#sensitivity-analysis); 134,720 agents × 5 runs per value)

| Parameter | S1 | S2 | S3 |
|---|---|---|---|
| `screening_efficiency` | — | −0.26 * | −0.95 * |
| `pgt_uptake` | — | −0.20 * | −0.90 * |
| `screening_coverage` | — | −0.14 * | −0.83 * |
| `pgt_efficiency` | — | +0.03 | +0.09 * |
| `ethnic_assortativity` | +0.03 | +0.01 | +0.03 |
| `fertility_recovery` | +0.01 | −0.01 | 0.00 |

`*` p < 0.05.

- The three links "find the couple → offer PGT → the couple accepts" matter about equally, so they act as a product. A simple rule reproduces the scenario effects: reduction ≈ coverage × sensitivity × uptake × share of patients who are not heterozygotes (≈ 0.75). S3: 0.8 × 0.8 × 0.85 × 0.75 ≈ 0.41 (model −45 %); S2: 0.6 × 0.3 × 0.5 × 0.75 ≈ 0.07 (model −7 %).
- S2 is weak because of one bottleneck, screening sensitivity 0.3: the weakest link limits the whole chain.
- PGT success hardly matters and even has a small positive index: a failed PGT cycle means no birth that year, so an affected child is not born whatever the success rate; higher success only adds N/M children, and heterozygotes are sometimes ill.
- Assortativity is not significant in any scenario (see [Assortative marriage](#assortative-marriage-why-its-effect-is-small-in-armenia)); `fertility_recovery` is treatment, not prevention, and does not change prevalence.
- In S1 the share of diagnosed patients (0–49) grows from ≈ 38 % in 2024 to ≈ 76 % in 2124, because the diagnosis probability keeps its linear growth: the status quo includes slowly improving medicine.

**Factorial experiment** (see [Factorial experiment](#factorial-experiment-testing-the-hypothesis); 50,000 agents × 10 runs, rerun on 2026-12-04 with the recalibrated parameters)

| Year | Outcome | С + А | Ф | Difference, p.p. |
|---|---|---|---|---|
| 2070 | share of M/M genotypes | −28.7 % | +0.4 % | 29.1 ± 2.5 |
| 2070 | prevalence 0–49 | −39.1 % | +0.5 % | 39.6 ± 2.1 |
| 2124 | share of M/M genotypes | −58.2 % | +2.0 % | 60.2 ± 4.0 |
| 2124 | prevalence 0–49 | −44.9 % | +0.8 % | 45.6 ± 6.7 |

All four differences: p < 0.001 (paired t-test by seed; the CSV shows `0,0` after rounding). The hypothesis is confirmed.

- Main effects, 2124, share of M/M: С ≈ 57 p.p. (p < 0.001), А ≈ 2 p.p. (p = 0.01; for prevalence p = 0.05; not significant in 2070), Ф ≈ 0 ± 2 p.p.; С × А interaction not significant (p = 0.14–0.77).
- Almost all of the effect comes from screening with PGT: every cell with С is at −57 … −58 %, every cell without С is near zero. Reduced assortativity adds only ≈ 2 p.p. and does not strengthen screening.
- Pharmacotherapy treats patients but does not change which genotypes are born; its small positive change (+2 %, not significant) is consistent with better fertility of patients.
- Cell Ф + С + А equals Scenario 3 and agrees with the full-scale run (M/M −58 % vs M694V homozygotes −60 %; prevalence −45 %).

**Two-way analysis: screening coverage × PGT uptake** (see [Two-way analysis](#two-way-analysis-screening-coverage--pgt-uptake); 5 × 5 grid, 50,000 agents × 5 runs, reduction of prevalence 0–49 by 2066–2070)

- The product rule holds over the whole grid: reduction ≈ 0.8 × coverage × sensitivity (0.8) × uptake, R² = 0.97 over 25 cells; the mean residual (2.6 p.p.) is a third of the spread between runs within a cell (± 8 p.p.), so deviations from the rule are noise.
- A weak link is not compensated by a strong one: coverage 100 % with uptake 20 % gives only −16 %; the maximum (100 % × 100 %) is −59 % by 2070.
- The cell closest to Scenario 3 (coverage 0.8, uptake 0.8) gives −40 %, as the full-scale Scenario 3 in 2070.

Minimal screening coverage that reaches the target reduction of 25 % by 2070:

| PGT uptake | Grid (`minimal_coverage.csv`) | Product rule |
|---|---|---|
| 20 % | not reached | not reachable (≈ 196 % needed) |
| 40 % | 100 % | 98 % |
| 60 % | 80 % | 65 % |
| 80 % | 60 % | 49 % |
| 100 % | 40 % | 39 % |

With screening sensitivity 0.8, the target is reached when coverage × uptake ≥ ≈ 0.4 (for example 80 % × 50 % or 60 % × 65 %).

All analyses in this section (scenarios, sensitivity, factorial, assortativity, two-way) were run on 2026-12-04/05 with the recalibrated parameters.

---

## How the model works

### Initial population (1950)

- 1,347,200 agents with the 1950 age structure.
- Ethnicity 90 % Armenian / 10 % Other (`founder_ethnic_distribution`).
- Armenians receive two *MEFV* alleles drawn from the 1950 allele frequencies (`allele_frequencies`: N 0.904, M694V 0.0437, V726A 0.0292, M680I 0.0192, R761H 0.0036); others are N/N.
- Every founder "lives" their life up to 1950 (onset of symptoms and possible incidental diagnosis), so the 1950 population already contains patients.
- Couples and families are formed: a man marries within his ethnic group with probability 0.85 (historical assortativity); children are assigned to mothers 18–45 years older, and their genotypes and ethnicity follow their parents. Since a child's genotype is replaced by the inherited one, the child's clinical history is erased and the years up to 1950 are lived again with the new genotype (before this fix ~0.6 % of patients alive in 2024 had no mutation).

### Yearly loop (1950–2124)

For every living agent, in this order:

**1. Ageing and death.** Age +1. The **number** of deaths in the year equals the official crude death rate × population. Age weights (infants 2.0, children 0.15, adults 0.3, 45–64 1.2, 65+ from 2.5 rising to 6.5) only decide **who** dies: every year the base probability is rescaled so that the expected number of deaths matches the official rate exactly. Nobody lives beyond `max_age_limit` (85); these deaths are counted within the official number.

**2. Onset of symptoms** (people with at least one mutation, without symptoms yet). Yearly probability by genotype: compound heterozygotes 4.6 %, M694V homozygotes 2.0 %, other homozygotes 1.4 %, heterozygotes 0.04 %. It decreases with age (×0.3 from 25 years, ×0.03 from 40): onset after 40 is rare, 2–3.4 % of patients in Armenian and Turkish cohorts, and in the model 2–4 % of patients over a lifetime fall ill after 40. At onset:
   - severity (mild / moderate / severe) is drawn by genotype — M694V homozygotes are the most severe;
   - **colchicine resistance** is drawn once, by genotype (M694V homozygotes 15 %, compound heterozygotes with M694V 6 %, others 1.5 %). Resistance is innate: it does not develop with treatment.

**3. Diagnosis** (patients with symptoms, not yet diagnosed). Three channels, checked in order:
   - **screening** (Scenarios 2–3, from 2010): probability `screening_coverage × screening_efficiency` per year;
   - **systemic clinical diagnosis** (from 1990): probability `0.00095 × (year − 1986)`, × 1.3 for children (≤ 18) or × 0.8 for adults, × severity (severe 1.5, moderate and mild 0.6). It grows slowly every year, reflecting improving medicine. Mild forms are diagnosed as often as moderate ones: with a much lower multiplier (the earlier 0.05) only one symptomatic heterozygote in five was ever diagnosed, and heterozygotes made up 16 % of diagnosed patients instead of 25 % in the Armenian patient cohort (Kriegshäuser et al., 2018);
   - **incidental finding**: 0.8 % per year (10 times lower for mild forms), in any year.

**4. Treatment.**
   - **Colchicine** has been used for FMF since **1972** (`colchicine_start_year`). A diagnosis can be made earlier, but treatment starts only from 1972; everyone diagnosed before 1972 starts colchicine in 1972.
   - Resistance shows only in patients on colchicine. Resistant diagnosed patients can receive **biologics** with yearly probability `bio_access_prob` (from 2010).

After the loop over agents:

**5. New couples.** Single men 18–60 look for a partner among single women 18–45: of their own ethnic group with probability = assortativity of the current year, otherwise any. Siblings cannot marry.

**6. Births.** For every woman 18–45 with a living partner:
   - she can conceive if at least 2 years have passed since the last birth. If she has symptoms, a share `disease_fertility_penalty` (0.3) of years is lost; effective treatment (colchicine without resistance, or biologics) removes a share `fertility_recovery_at(year)` of this loss;
   - the **number** of births in the year equals the official crude birth rate × population. Each woman's weight = age-specific fertility × penalty for the number of children (×0.8 for the 3rd, ×0.4 for the 4th, ×0.1 after); the base probability is rescaled every year so that the expected number of births matches the official rate exactly;
   - **the genotype of the child is drawn once** by Mendel: one random allele from each parent;
   - **screening and PGT** (Scenarios 2–3): every couple is offered screening once (with probability `screening_coverage`). If both partners are carriers, the couple is detected with probability `screening_efficiency`. From 2018 a detected couple chooses PGT with probability `pgt_uptake`. A PGT cycle succeeds with probability `pgt_efficiency` — then a clinically healthy embryo (N/N or N/M) is chosen; if it fails, there is no birth that year;
   - couples without PGT have the child naturally. **The model contains no termination of pregnancy and no refusal of an affected child.**
   - **ethnicity is inherited**: a child of parents of the same group belongs to it; a child of a mixed couple takes the father's or the mother's ethnicity with probability ½. The Other group starts without *MEFV* mutations and receives them only through mixed marriages, so the groups keep different allele frequencies and assortativity affects the frequency of affected genotypes (Wahlund effect). With 10 % Other the effect is bounded: in Scenario 1 settings, lowering assortativity after 2010 from 0.85 to 0.55 (or to 0) reduces the share of M/M genotypes in 2124 by ≈ 5.5 % (≈ 6 %) and prevalence 0–49 by ≈ 2 % (≈ 4 %).

**8. Statistics** of the year are collected (see [Metrics](#metrics-what-each-column-means)).

### Random numbers and reproducibility

Run *k* of every scenario uses the same seed *k* (`run_optimized.seed_for_run`). Since scenarios are identical before 2010, this is the method of **common random numbers**: differences between scenarios reflect the interventions, not chance, and fewer runs are needed to compare scenarios. The seed of every run is stored in the `seed` column.

---

## Calibration and validation

### Calibration targets (Scenario 1, year 2024)

| Metric | Model | Target | Source of the target |
|---|---|---|---|
| Prevalence of FMF, 0–49 years | 0.500 % | 0.51 % | Epidemiological estimate |
| M694V homozygotes among patients | 10.7 % | 11.12 % | Kriegshäuser et al., 2018, Table 1 |
| Compound heterozygotes among patients | 58.6 % | 58.26 % | Kriegshäuser et al., 2018, Table 1 |
| Heterozygotes among patients | 25.9 % |
| Other homozygotes among patients | 4.8 % | 5.13 % | Kriegshäuser et al., 2018, Table 1 | 25.33 % | Kriegshäuser et al., 2018, Table 1 |
| Heterozygotes among **diagnosed** patients | ≈ 21 % | 25.33 % | Kriegshäuser et al., 2018, Table 1 |
| Diagnosed (all ages), 2012 → 2018 → 2024 | 0.170 → 0.207 → 0.241 % | 0.175 → 0.206 → 0.246 % | MoH registry, `Registered_total` |
| Resistant among diagnosed | 4.8 % | ~5 % | Clinics of Armenia |

Values: 100 runs × 50,000 agents (the refined stage 2 runs; prevalence and genotype shares pooled over all slopes, registry and diagnosed shares at slope 0.00095); resistance from the earlier 5-run verification. Recalibration history: on 2026-12-02 mild forms 0.05 → 0.6 (slope and intercept × 0.68); on 2026-12-04 other homozygotes added to stage 1 (`onset_prob` 0.005 → 0.014, the other three lowered slightly to keep the prevalence) and the slope refined to 0.00095 (mean registry deviation ≈ 0 % in 2012–2024). Adding other homozygotes lowered the heterozygote share among diagnosed patients from ≈ 22.5 % to ≈ 21 %; the slope does not change it, and the mild-form multiplier is already at its ceiling.

### Calibration procedure (`calibration.py`)

Unknown parameters are fitted by a **grid search** on Scenario 1 (status quo). Every cell of the grid is run several times with the same seeds (common random numbers); the error of a cell is the root-mean-square relative deviation from the targets, and the cell with the smallest error is chosen.

| Stage | Parameters (grid) | Targets | Error |
|---|---|---|---|
| 1. Onset | `onset_prob` of heterozygotes (0.0003, 0.00045, 0.0006), compound heterozygotes (0.04, 0.051, 0.06), M694V homozygotes (0.02, 0.025, 0.03), other homozygotes (0.005, 0.01, 0.0125, 0.015) — 108 cells | prevalence 0–49 in 2020–2024 (0.51 %); genotype shares among patients 0–49 (Kriegshäuser 2018, Table 1) | RMS of the 5 relative errors |
| 2. Diagnosis | `diagnosis_slope` 0.0006 … 0.0013 (7 values; the intercept keeps the zero year 1985.86), mild-form multiplier 0.05 … 0.6 (5 values) — 35 cells | registered patients, % of population, 2012–2024 (MoH registry); share of heterozygotes among diagnosed patients (25.33 %) | √((RMS registry error² + heterozygote error²) / 2) |
| 2a. Diagnosis, refined | `diagnosis_slope` 0.0008 … 0.001 in steps of 0.00005, mild multiplier 0.6 — 5 cells × 20 runs | same as stage 2 | same as stage 2 |

**Response surface (stage 1).** With 108 cells and 3 runs each, the best single cell is partly luck. Each output (prevalence and the four genotype shares) is therefore fitted by a quadratic regression on the four `onset_prob` values over all cells (R² 0.76–0.96; residual SD ≈ the run-to-run standard error, i.e. what remains is noise), and the optimum is searched on a fine grid inside the range of the original grid, without extrapolation. Output: `onset_surface_optimum.csv`, `onset_surface_fit.csv`.

Other homozygotes (≈ 5 % of patients) were first left at `onset_prob` 0.005; verification then showed only ≈ 1 % of them among diagnosed patients (vs 5.13 %), so they were added to stage 1. Stage 2 uses the `onset_prob` from `ModelParams`, so stage 1 runs first.

```bash
cd thesis/src
python calibration.py                    # both stages, 50,000 agents × 3 runs per cell
python calibration.py diagnosis          # stage 2 only
python calibration.py onset 20000 2      # stage 1 only, quick trial
python calibration.py surface            # stage 1 optimum from the saved grid, no new runs
python calibration.py refine             # stage 2 refined: fine slope steps, 20 runs per cell
```

Output in `thesis/calibration/`: `onset_grid.csv`, `diagnosis_grid.csv` (all cells sorted by error, the first row is the chosen one), `onset_error_surface.png`, `diagnosis_error_surface.png` (heat maps of the error; the frame marks the best cell) and the raw runs. The script only reports the best values; they are copied into `ModelParams.py` by hand. The coarse stage 2 grid gives a flat minimum (slope 0.0008–0.001 at multiplier 0.6) where the differences between cells are smaller than the noise of 3 runs; the refined stage resolves it with finer steps and more runs and writes `diagnosis_refined_grid.csv` and `diagnosis_refined_error.png` (the error of every run as dots, the error of the mean as a line, the current `ModelParams` value as a dotted line).

The cohort of the patient centre consists of diagnosed patients, so the genotype shares are checked twice: among all symptomatic patients (→ `onset_prob`) and among diagnosed ones (→ `diagnosis_severity_multiplier`). M694V homozygotes remain somewhat over-represented among diagnosed patients (≈ 15 % vs 11 %), because severe forms are still diagnosed faster.

Kriegshäuser G. et al. Clinical and genetic heterogeneity in a large cohort of Armenian patients with late-onset familial Mediterranean fever. *Genet Med.* 2018;20(12):1583–1588. doi:10.1038/gim.2018.46 — 10,370 Armenian FMF patients, 2005–2016.

**Calibration vs validation.** Data used to fit a parameter cannot validate the model. The genotype shares (→ `onset_prob`) and the cumulative registry 2012–2024 (→ diagnosis parameters) are calibration targets, so the good fit to the registry (MAPE ≈ 2.2 %, mean model/real 0.99, r ≈ 0.97) shows the quality of the calibration, not independent validation. Independent checks are the yearly first-time registrations and the age of onset (see [Verification and tests](#verification-and-tests)).

### Demography

Every year the model reproduces the official crude birth and death rates (`birth_rate_full_1950_2125.csv`, `death_rate_full_1950_2125.csv`). Starting from 1,347,200 people in 1950:

| Year | Model | Natural growth by official rates | Real population |
|---|---|---|---|
| 1970 | 2.08 M | 2.10 M | 2.49 M |
| 1990 | 2.87 M | 2.90 M | ~3.3 M |
| 2012 | 3.25 M | 3.32 M | 3.02 M |
| 2024 | 3.37 M | 3.47 M | 3.00 M |
| 2050 | 3.50 M | 3.61 M | — |
| 2124 | 2.95 M | 3.93 M | — |

The difference from the real population is migration (inflow in the 1960–80s, emigration after 1990), which the model does not include. After ~2070 the model's death rate is higher than the projected one: the projected rates (births 10.5, deaths 9.3 per 1,000) would require a life expectancy far beyond `max_age_limit` = 85 in a closed population, so every year a whole 85-year-old cohort dies on top of the projected deaths. All results are therefore expressed in % of the population; absolute numbers for Armenia are obtained by multiplying by the real population.

The diagnosis parameters (`diagnosis_slope`, `diagnosis_intercept`, `diagnosis_min_prob`, `diagnosis_incidental_prob`) were fitted so that Scenario 1 reproduces the registry. With this calibration medicine in the status quo finds about 40 % of symptomatic patients by 2024, and screening in Scenarios 2–3 raises this to 90–99 %.

### Validation against the Ministry of Health registry

`real_data_validation_scenario.py` compares the model with `FMF_data2.csv` for 2012–2024, **all ages, whole population** (numerator and denominator always refer to the same group):

| Validation | Model | Real data |
|---|---|---|
| **1. Cumulative** — all registered patients | diagnosed alive / population | `Registered_total / Total population_Total` |
| **2. Yearly** — newly registered | diagnosed for the first time this year / population | `Total first time_Total / Total population_Total` |

For each scenario it saves bar charts with the spread between runs as error bars, a table by year, and goodness-of-fit metrics (MAPE, mean model/real ratio, Pearson r). Only **Scenario 1** describes reality and should match the registry; Scenarios 2–3 are counterfactual after 2010 and are expected to differ.

Underdiagnosis = all patients with symptoms in the model (all ages) − registered patients.

**Results (Scenario 1, full scale, 2012–2024).**

| Validation | MAPE | Mean model / real | Pearson r |
|---|---|---|---|
| 1. Cumulative (calibration target) | 2.2 % | 0.99 | 0.97 |
| 2. Yearly first-time (independent) | 47 % | 0.53 | −0.16 |

- **Validation 1** reproduces the registry: 0.167 → 0.242 % vs 0.175 → 0.246 %. It is a calibration target, not an independent check.
- **Validation 2 fails on level:** the model diagnoses ≈ 0.0095 % of the population per year for the first time, the registry registers ≈ 0.019 %. The two registry series are not consistent with a closed population: from `Registered_total` and `Total first time_Total`, the registry loses on average **6.2 % of registered patients per year** (registered last year + first-time − registered this year; 1.3–15.7 % in single years). In the model, which has no emigration and no removal from the register, only deaths remove diagnosed patients (≈ 1.6 % per year). With the stock calibrated, the model therefore needs half as many new diagnoses. The extra outflow in the registry is most likely emigration, loss to follow-up / removal from the register, revised diagnoses and repeated "first-time" registrations; the registry does not allow these to be separated.
- The year-to-year pattern of first-time registrations (e.g. the dip in 2020 and peaks in 2021 and 2023) is administrative and is not expected in the model (r ≈ 0).
- **Underdiagnosis:** in 2024 the model has 0.56 % of the population with symptoms (all ages) against 0.246 % registered, i.e. ≈ 57 % of patients are not registered.

---

## Verification and tests

The checks follow the usual scheme for simulation models (Sargent, 2013; for agent-based models the ODD protocol and TRACE documentation, Grimm et al.):

| Stage | Question | Where |
|---|---|---|
| 1. Conceptual validity | Is every rule based on a source? | `ModelParams.py` comments, calibration table above |
| 2. **Verification** | Does the code do what was intended? | `tests/test_verification.py`, `verification/table_verification.csv` |
| 3. Calibration | Which parameters were fitted, to which data? | `verification/table_calibration_vs_validation.csv` |
| 4. **Validation** | Does the model match data it was *not* fitted to? | `verification/table_onset_validation.csv`, registry first-time registrations |
| 5. Uncertainty | How robust are the conclusions? | spread between runs, sensitivity analysis, two-way analysis |

### Verification (all checks pass; 50,000 agents × 5 runs)

| Check | Model | Expected |
|---|---|---|
| Negative control (all founders N/N): patients / carriers 1950–2024 | 0 / 0 | 0 / 0 |
| Hardy–Weinberg, 2024: M694V homozygotes | 1,090 | 965 (N·q²) |
| Hardy–Weinberg, 2024: two mutations (M/M) | 4,961 | 4,585 (N·q²) |
| Allele frequencies 1950 → 2024 | M694V −1.4 %, V726A −1.6 %, M680I −1.6 %, R761H −0.3 % | no systematic shift (< 10 %; < 30 % for rare alleles — random drift) |
| Birth and death rates vs official, 1951–2024 | mean error 1.8 % / 2.8 % | < 5 % |
| Scenarios 1 and 3 with the same seed before 2010 | identical | identical |
| Same seed in different processes | identical | identical |
| Children born after PGT with two mutations | 0 | 0 |

### Validation: age of onset (Kriegshäuser et al., 2018)

Model: diagnosed patients alive in 2016 (the cohort covers 2005–2016).

| Metric | Model | Article | |
|---|---|---|---|
| Mean age of onset, onset < 40 years | 11.1 ± 0.8 | 11.86 | matches |
| Onset ≥ 40 among M694V homozygotes | 0 % (≈ 30 patients per run) | 1.04 % (12 / 1,153) | matches |
| Onset before 10 / before 20 years | 50 % / 83 % | ≈ 60 % / ≈ 90 % | close |
| Onset ≥ 40 years | 0.3 % ± 0.9 | ≤ 3.40 % (354 / 10,370; upper bound) | below the upper bound |

In the article the age of onset comes from the patient's history. When a patient first sees a doctor late in life, earlier mild episodes (abdominal pain, fever attributed to other causes) may be forgotten or not linked to FMF, which shifts the reported onset to a later age. The published 3.4 % is therefore an upper bound of the true share of late onset, and the lower value in the model does not indicate a model error. The model's `age_of_onset` is the age of the first symptoms, not the age of diagnosis or of the first visit.

**Lifetime share of late onset.** The cohort snapshot is young (mean age ≈ 46, most patients have not yet reached 40), so it cannot show how often the disease starts after 40 over a whole life. This share follows directly from the onset rates: with the earlier multiplier 0.11 after 40 it was 6–14 % of patients depending on genotype, and a compound heterozygote without symptoms at 40 still had a 20 % chance to fall ill later, which contradicts the clinical picture (onset rarely after the fourth decade; 2 % in a Turkish cohort of 2,020 patients, 3.4 % in the Armenian one, mostly mild forms). The multiplier was lowered to 0.03, giving 2–4 % (M694V homozygotes 3.2 %, compound 2.0 %, other homozygotes 3.5 %, heterozygotes 4.3 %).

### Why the model is not tested on other populations

A test on other populations (e.g. Turks or North African Jews) cannot be interpreted. The key parameters are calibrated to Armenian data: genotype penetrance to the genotype structure of Armenian patients, diagnosis to the Ministry of Health registry, demography to the official statistics of Armenia. Other populations differ in all of these: mutation spectrum (including the low-penetrance E148Q, which the model does not include), penetrance, health care and marriage structure. A mismatch could not be told apart from a model error, and a match would not prove the model correct. A meaningful test would require recalibrating the model to each population, which is building a new model rather than testing this one. The model's purpose is to evaluate screening and PGT in Armenia, so verification and validation use Armenian parameters and data.

### Running the tests

```bash
cd thesis
python tests/test_verification.py        # without pytest
python -m pytest tests -v                # with pytest
```

15 tests, 50,000 agents × 3 runs, a few minutes.

---

## Assortative marriage: why its effect is small in Armenia

Assortative marriage does not change allele frequencies; it only changes the share of homozygotes (Wahlund effect). If a minority of share *w* carries no mutations and the majority has frequency *q*, the share of M/M genotypes is (1 − *w*)·*q*² when marriages stay within groups and ((1 − *w*)·*q*)² under full mixing. **The largest possible reduction from lowering assortativity equals the minority share *w*.** In Armenia this was ~12 % in 1959 and ~2 % in 2001–2011 (census data; most Azerbaijanis and Russians emigrated around 1990). The model keeps 10 % (no migration), so its estimate of the effect is an upper bound.

Assortativity *a* is the share of people who look for a partner of their own group; the others choose at random. The share of mixed marriages of the majority is therefore (1 − *a*)·*w*: with *w* = 10 % it is 1.5 % at *a* = 0.85, 4.5 % at 0.55 (Scenario 3) and 10 % at 0.

`assortativity_analysis.py` proves this with the model: minority share 2–50 % × assortativity after 2010 of 0.85 or 0, paired runs, reduction of the M/M share by 2124, compared with two theoretical ceilings (groups as in 1950, and groups as they are in 2124 after mutations have entered the minority through mixed marriages).

Results (rerun on 2026-12-04 with the recalibrated parameters; reduction of the M/M share by 2124, assortativity 0.85 → 0 after 2010, ± 95 % CI):

| Minority share | Model | Ceiling, groups of 1950 | Ceiling, group frequencies of 2124 |
|---|---|---|---|
| 2 % | −1.0 % ± 5.3 | 2 % | 0.7 % |
| 5 % | −0.7 % ± 6.9 | 5 % | 1.9 % |
| 10 % (as in the model) | −4.8 % ± 3.9 | 10 % | 4.2 % |
| 20 % | −8.0 % ± 6.7 | 20 % | 8.1 % |
| 30 % | −13.4 % ± 5.7 | 30 % | 14.2 % |
| 50 % | −27.8 % ± 3.2 | 50 % | 28.8 % |

- The model matches the 2124 ceiling within 1 p.p. at every minority share, so the mechanism is implemented correctly and the result follows from a simple formula.
- The real ceiling is about half of the naive one (*w*): mutations enter the minority through mixed marriages, the group frequencies converge, and mixing them gains less.
- At the Armenian minority share (≈ 2 %) the effect cannot be distinguished from zero; even at 12 % (1959) it would be ≈ 5 %.
- Agreement with the factorial experiment: with a 10 % minority, full mixing gives −4.8 %; Scenario 3 lowers assortativity only from 0.85 to 0.55, about a third of the way (0.30 / 0.85), so the expected effect is ≈ 4.8 × 0.35 ≈ 1.7 p.p. — the factorial experiment gives ≈ 2 p.p.

```bash
cd thesis/src
python assortativity_analysis.py         # 50,000 agents × 10 runs, ~1 h
```

Output in `thesis/assortativity_analysis/`: `assortativity_effect.png`, `assortativity_effect.csv`, `assortativity_raw_runs.csv`. At least 10 runs are needed: the effect is a few percent, while the M/M share varies by ~5 % between runs at 50,000 agents.

---

## Factorial experiment: testing the hypothesis

Hypothesis: genetic screening and counselling (with PGT) under reduced assortative marriage reduce the frequency of vulnerable FMF genotypes more than better access to pharmacotherapy.

In Scenarios 2–3 all interventions change together, so their contributions cannot be separated. `factorial_analysis.py` switches three factors on and off in all 2³ = 8 combinations on top of Scenario 1; "on" values are those of Scenario 3, so all three together equal Scenario 3:

| Factor | Off (Scenario 1) | On (Scenario 3) |
|---|---|---|
| Ф — pharmacotherapy | `fertility_recovery` 0.5, biologics 0 | 0.95, 0.15 |
| С — screening + PGT | none | coverage 0.8, sensitivity 0.8, PGT uptake 0.85, PGT success 0.85 |
| А — lower assortativity | 0.85 | 0.55 |

Outcomes: share of M/M genotypes (the "vulnerable genotypes" of the hypothesis) and prevalence 0–49, averaged over 2061–2070 and 2115–2124. Every cell is compared with the Scenario 1 run with the same seed. The script reports the reduction in every cell, the main effect of each factor and the С × А interaction (classical 2^k estimates, 95 % CI, t-test), and the direct test of the hypothesis: cell "С + А" vs cell "Ф", paired by seed.

```bash
cd thesis/src
python factorial_analysis.py             # 50,000 agents × 10 runs, ~40–60 min
```

Output in `thesis/factorial_analysis/`: `factorial_cells.csv`, `factorial_main_effects.csv`, `factorial_hypothesis.csv`, `factorial_cells_2070.png`, `factorial_cells_2124.png`, `factorial_raw_runs.csv`.

---

## Metrics: what each column means

The model stores two groups of metrics. **Do not mix them:** compare numerators and denominators from the same group only.

| Column | Definition | Typical value (S1, 2024) |
|---|---|---|
| `prevalence_total_pct` | patients with symptoms / population, **0–49 years** (calibration target 0.51 %) | 0.505 % |
| `total_affected`, `diagnosed`, `on_colchicine`, `undiagnosed_symptomatic` | numbers of people, **0–49 years** | |
| `diagnosed_pct` | diagnosed / patients with symptoms, 0–49 years | ~38 % |
| `*_in_affected_pct` | genotype shares among patients with symptoms, 0–49 years | |
| `m694v_homo_absolute` | M694V homozygotes **with symptoms**, 0–49 years | |
| `prevalence_all_ages_pct` | patients with symptoms / population, **all ages** | 0.56 % |
| `affected_all_ages`, `diagnosed_all_ages` | numbers of people, all ages | |
| `diagnosed_all_ages_pct` | diagnosed / population, all ages — **compared with the registry** | 0.24 % |
| `new_diagnoses`, `new_diagnoses_pct` | diagnosed for the first time this year (all ages) | |
| `diagnostic_coverage` | diagnosed / patients with symptoms, all ages | |
| `carriers_all_ages`, `carrier_frequency_pct` | carriers of one mutation (N/M), all ages | ~16 % |
| `children_healthy / _carrier / _affected` | cumulative births by genotype of the child | |
| `mendel_<couple type>_<status>_pct` | Mendelian check on natural (non-PGT) births | |
| `pgt_births`, `prevented_fmf_births` | births after PGT; of them, births that would have been affected without PGT | |
| `scenario`, `run_id`, `seed` | scenario name, run number, random seed | |

The fast test mode (`fast_test.py`) collects light statistics, in which all metrics refer to all ages (`prevalence_all_ages_pct`, `diagnosed_all_ages`, …).

---

## Sensitivity analysis

One-factor-at-a-time (OFAT): each parameter is varied over a range while the others keep their scenario values.

- Every value and the baseline get `SENSITIVITY_RUNS_PER_VALUE` runs (5).
- Results are compared in `SENSITIVITY_TARGET_YEAR` (2124): screening (from 2010) and PGT (from 2018) act over generations, so their effect is not visible in 2024.
- **Index S** = relative change of a metric when the parameter goes through its whole tested range, estimated by linear regression over all runs (baseline included): `S = slope × (x_max − x_min) / y_base`. It is defined even for parameters whose baseline value is 0, so indices are comparable across parameters and scenarios. 95 % CI, p-value and R² are reported; the classical elasticity at the baseline point is stored as well.
- Tornado diagrams show S in % with 95 % CIs; `*` marks p < 0.05.
- Scenario 1 analyses only assortativity and `fertility_recovery`: screening and PGT do not exist in the status quo, so their parameters have no effect there.

---

## Two-way analysis: screening coverage × PGT uptake

The sensitivity analysis showed that the effect of the programme is a **chain of multipliers**: coverage × screening sensitivity × PGT uptake (PGT success hardly matters: a failed cycle means no birth that year, see [Results](#results)). A small factor cannot be compensated by the others, and a one-factor-at-a-time analysis does not show this interaction. Scenarios 2 and 3 are only two points of the parameter space.

`two_way_analysis.py` runs a 5 × 5 grid of the two parameters a health programme controls — screening coverage and PGT uptake (0.2 … 1.0 each):

- everything else is Scenario 1 (status quo social parameters and treatment), so the map shows the effect of the programme only;
- technology quality is fixed at the Scenario 3 level: screening sensitivity 0.8, PGT success 0.85;
- outcome: reduction of FMF prevalence (0–49 years) relative to Scenario 1, averaged over 2066–2070; every run is paired with the Scenario 1 run with the same seed (common random numbers);
- the heat map marks the boundary of the target reduction (`TARGET_REDUCTION_PCT`, 25 %), and `minimal_coverage.csv` gives the minimal coverage that reaches it for each level of uptake.

Use at least 50,000 agents × 5 runs: at 10,000 × 2 the spread between runs is ±10–15 percentage points.

---

## Output files

### `scenario_N/` (from `FMFmodel.py`)

| File | Content |
|---|---|
| `monte_carlo_all_runs.csv` | All metrics for every year and every run |
| `yearly_median_1950_2125.csv` | Median, 2.5–97.5 % and quartiles over runs for every year |
| `monte_carlo_summary.csv` | Validation of the ensemble in 2024: mean, 95 % CI, comparison with targets |
| `scenario_N_yearly_analysis_summary.txt` | Year-by-year medians of key metrics |
| `scenario_N_calibration_check.txt` | Genotype calibration check |
| `scenario_N_allele_report_calibration.txt` | Allele frequencies and drift |
| `scenario_N_final_report_detailed.txt` | Final summary of the detailed run |
| `scenario_N_fertility_impact.txt` | Fertility, treatment and resistance |
| `report_scenario_N_2124.csv` | Agent-level snapshot of the detailed run (CSV: millions of rows do not fit into Excel) |
| `scenario_N_screening_efficiency.txt` | Screening (Scenarios 2–3) |
| `scenario_N_pgt_detailed_report.txt` | PGT use and its effect (Scenario 3) |
| `scenario_N_biologics_report.txt` | Resistant patients and biologics (Scenario 3) |

### `comparison_all_scenarios/` — the three scenarios on one plot

`all_scenarios_prevalence_with_zones.png` (prevalence 0–49 with intervention periods), `all_scenarios_prevented_cases.png`, genotype shares among patients (`*_in_affected_pct.png`), `all_scenarios_m694v_homo_absolute.png`, `all_scenarios_m694v_homo_prevalence_pct.png`, `all_scenarios_affected_all_ages.png`, `all_scenarios_carriers_all_ages.png`.

### `comparison_results_sc1_sc2/`, `_sc1_sc3/`, `_sc2_sc3/` — pairwise comparisons

`comparison_prevalence_total_pct.png`, `comparison_on_colchicine.png`, `comparison_prevented_births_total.png`, `comparison_m694v_homo_in_affected_pct.png`.

### `sensitivity_scenario_N/`

`sensitivity_results.csv` (all runs), `sensitivity_indices.csv` (S, CI, p, R², elasticity), `sensitivity_report.txt`, `sensitivity_metadata.json`, `tornado_<metric>.png`.

### From `real_data_validation_scenario.py`

| Path | Content |
|---|---|
| `results_scenario_N/figures/model_validation_scenario_N.png` | Validation 1: diagnosed vs registered |
| `results_scenario_N/figures/model_validation_new_cases_scenario_N.png` | Validation 2: newly diagnosed vs first-time registered |
| `results_scenario_N/figures/underdiagnosis_scenario_N.png` | All patients in the model vs registered |
| `results_scenario_N/tables/validation_table_scenario_N.csv` | Model and real values by year |
| `results_scenario_N/statistics/validation_metrics_scenario_N.csv` | MAPE, model/real ratio, Pearson r |
| `validation_all_scenarios/underdiagnosis_panels_2x2_final.png` | Underdiagnosis in the three scenarios |

### `verification/` (from `verification.py`)

CSV files use `;` and UTF-8 with BOM, so they open correctly in Russian Excel; all tables are also in `verification_tables.xlsx`.

| File | Content |
|---|---|
| `table_verification.csv` | Verification checks with pass / fail |
| `table_onset_validation.csv` | Age of onset and genotype shares vs Kriegshäuser et al., 2018 |
| `table_calibration_vs_validation.csv` | Which data were used for calibration and which for validation |
| `table_results_by_year.csv` | Negative control and Armenia by year, mean (±95 % CI) |
| `verification_raw_runs.csv`, `cohort_snapshots.csv` | Raw data of all runs |

### `two_way_analysis/` (from `two_way_analysis.py`)

`two_way_heatmap.png` (reduction map with the target boundary), `two_way_grid.csv` (reduction, 95 % CI and prevalence for every cell), `minimal_coverage.csv`.

---

## Parameters

Every number used by the model is defined in `src/ModelParams.py`, grouped and commented: scenario, time, demography, social behaviour, genetics, clinic, diagnosis. The most important ones besides the scenario parameters:

| Group | Parameters |
|---|---|
| Time | `systemic_diagnosis_start_year` 1990, `colchicine_start_year` 1972, `screening_start_year` 2010, `pgt_start_year` 2018, `intervention_start_year` 2010, `social_transition_years` 30 |
| Demography | `max_age_limit` 85, `birth_cooldown` 2, `children_penalty`, death age weights (the numbers of births and deaths come from the official rates) |
| Genetics | `allele_frequencies` (1950) |
| Clinic | `onset_prob` by genotype, onset age multipliers, `severity_weights_*`, `resistance_prob_by_genotype`, `disease_fertility_penalty` 0.3 |
| Diagnosis | `diagnosis_slope` 0.00095, `diagnosis_intercept` −1.8866, `diagnosis_min_prob` 0, `diagnosis_max_prob` 0.98, child / adult multipliers, `diagnosis_severity_multiplier`, `diagnosis_incidental_prob` 0.008 |

Values that change over time are obtained through one rule for the whole model: `assortativity_at(year)`, `fertility_recovery_at(year)`, `bio_access_at(year)`. `ModelParams.from_dictionary()` builds parameters for the sensitivity analysis and switches PGT on only together with screening.

---

## Assumptions and limitations

- **Closed population**: no migration. The ethnic composition changes only through marriage and inherited ethnicity; it stays ≈ 90 / 10 (the real share of non-Armenians fell to ~2 % mainly through migration, which the model does not include). The Other group is assumed to carry no *MEFV* mutations in 1950. The model population is 3.25–3.37 million in 2012–2024 instead of the real ~3.0 million; after ~2070 deaths exceed the projected rate because of the age limit (see [Demography](#demography)).
- **No de novo mutations**: only inherited *MEFV* variants.
- **A diagnosis is for life**: there is no deregistration or re-registration. The model therefore reproduces the cumulative registry well but gives fewer first-time registrations per year than the registry (≈0.008 % vs ≈0.019 % of the population), where around 6 % of patients leave the registry every year.
- **Partial response and pseudo-resistance** to colchicine (15–20 % of patients in clinical practice) are not modelled separately; they are included in aggregate in `fertility_recovery`. Only true, genetic resistance (~5 %) is modelled explicitly.
- **Resistance affects fertility and access to biologics only**; complications such as amyloidosis are not modelled.
- **Widowed agents do not form new couples.** The total number of births still follows the official birth rate.
- **PGT failure** means no birth in that year; the couple can try again in following years.
- Values of resistance by genotype are relative risks fitted to the overall level of ~5 %; they can be replaced by published values.
- **Penetrance is set by genotype class**, not by allele, and is fitted to the genotype structure of Armenian patients (Kriegshäuser et al., 2018). The data require the penetrance of M694V homozygotes to be ≈ 0.74 of that of compound heterozygotes; in the model (after recalibration) it is ≈ 0.46 vs ≈ 0.77 by age 85, and ≈ 0.35 for other homozygotes. Studies of other populations (e.g. North African Jews, Eyal et al., 2020) report penetrance close to 100 % for M694V/M694V; an earlier Armenian cohort (Sarkisian et al., 2005) also had more M694V homozygotes (20.9 %).
- **Heterozygotes can be ill** (~25 % of Armenian patients, Kriegshäuser et al., 2018). PGT selects N/N and N/M embryos, so it does not prevent this part of the disease.
---

## Using the model from Python

Run from `thesis/src`.

```python
import random
import numpy as np
from FMFmodel import load_demographic_data
from GenerationSimulation import GenerationSimulation
from ModelParams import ModelParams
import dataclasses

data = load_demographic_data()          # birth, death, TFR, age structure, age-specific fertility

# Scenario 3 with a smaller population, for a quick test
params = dataclasses.replace(ModelParams.scenario_3(), initial_population_size=20_000)

random.seed(0)
np.random.seed(0)
sim = GenerationSimulation(params, *data)            # keep_dead_agents=True by default (needed for reports)
yearly = sim.run_simulation_with_calibration()       # list of dicts, one per year 1950–2124

sim.print_population_stats("scenario_3")
sim.print_pgt_detailed_report()
```

One Monte Carlo run, as used by the ensemble (dead agents are not kept in memory):

```python
from run_optimized import run_single_simulation_optimized

rows = run_single_simulation_optimized(0, params, *data)   # run_id 0 -> seed 0
```

Quick parallel test with light statistics:

```bash
python fast_test.py --pop 20000 --runs 2
```
