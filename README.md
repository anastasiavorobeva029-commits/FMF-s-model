# FMF Population Simulation Model

**Agent-based model of Familial Mediterranean Fever (FMF) in the population of Armenia, 1950–2124: Mendelian inheritance, external migration, disease onset, diagnosis, treatment, and the effect of genetic screening of couples and preimplantation genetic testing (PGT).**

This repository holds the code and results of the research work (НИР) *"Modelling the dynamics of FMF prevalence in Armenia"*. Results in this file match the thesis text as of **2026-12-18**.

---

## Contents

1. [Overview](#overview)
2. [Project structure](#project-structure)
3. [Installation](#installation)
4. [Reproducing the thesis](#reproducing-the-thesis)
5. [Running the model](#running-the-model)
6. [Scenarios](#scenarios)
7. [Results](#results)
8. [How the model works](#how-the-model-works)
9. [Migration](#migration)
10. [Calibration](#calibration)
11. [Verification and validation](#verification-and-validation)
12. [Statistical comparison of scenarios](#statistical-comparison-of-scenarios)
13. [Sensitivity analysis](#sensitivity-analysis)
14. [Factorial experiment: testing the hypothesis](#factorial-experiment-testing-the-hypothesis)
15. [Assortative marriage: why its effect is small in Armenia](#assortative-marriage-why-its-effect-is-small-in-armenia)
16. [Two-way analysis: screening coverage × PGT uptake](#two-way-analysis-screening-coverage--pgt-uptake)
17. [Economic evaluation](#economic-evaluation)
18. [Transfer to other populations](#transfer-to-other-populations)
19. [Metrics: what each column means](#metrics-what-each-column-means)
20. [Output files](#output-files)
21. [Parameters](#parameters)
22. [Assumptions and limitations](#assumptions-and-limitations)
23. [Using the model from Python](#using-the-model-from-python)

---

## Overview

FMF is an autoinflammatory disease caused by mutations in the *MEFV* gene and inherited in an autosomal recessive way. It is especially common among Armenians, where M694V is the most frequent pathogenic variant. Because FMF depends on family structure, marriage patterns and reproductive decisions, it is modelled agent by agent: every person has a genotype, an ethnic group, a partner and children, a clinical course and a treatment history.

The model starts from the real population of Armenia in 1950 (**1,347,200 agents, scale 1:1**), simulates every year up to 2124 and compares three scenarios:

| Scenario | Idea |
|---|---|
| **1. Status quo** | What actually happened in 2010–2024 and its continuation: diagnosis and treatment, no mass screening, no PGT |
| **2. Moderate screening + limited PGT** | A realistic programme from 2010 (PGT from 2018); an upper bound of current practice |
| **3. Mass screening + wide PGT** | An optimistic state programme |

Research questions:
- How much do screening and PGT reduce FMF prevalence and the share of vulnerable (two-mutation) genotypes over several generations?
- **Hypothesis:** genetic screening and counselling with PGT, under reduced assortative marriage, reduce vulnerable genotypes more than better access to pharmacotherapy.
- Why does assortative (within-group) marriage matter so little in Armenia?
- What share of symptomatic patients is not registered (underdiagnosis)?
- What coverage and PGT uptake does a programme need to reach a given target?

Main answers (details in [Results](#results)):
- Status quo: prevalence (0–49 years) changes little over a century (−7 % in 2024–2124).
- Scenario 3: prevalence 0–49 −40 % by 2124 (all ages −38 %), share of M/M genotypes −58 %, M694V homozygotes −59 %, ≈ 12,000 affected births prevented.
- Scenario 2: only −6 %; current practice is not expected to change prevalence.
- The hypothesis is confirmed: screening with PGT gives 58 p.p. of the reduction of M/M; better treatment and lower assortativity give effects indistinguishable from zero.
- The effect is a product: reduction ≈ 0.73 × coverage × sensitivity × uptake.
- About 56 % of symptomatic patients are not on the Ministry of Health register.

---

## Project structure

```text
thesis/
├── src/
│   ├── FMFmodel.py                  # Entry point: scenarios, comparisons, sensitivity analysis
│   ├── ModelParams.py               # ALL model parameters with sources; scenario definitions
│   ├── GenerationSimulation.py      # Simulation engine: population, yearly loop, births, migration, statistics
│   ├── Agent.py                     # One person: genotype, ethnicity, onset, diagnosis, treatment, fertility
│   ├── migration.py                 # Net migration by ethnic group (residual method between census anchors)
│   ├── run_optimized.py             # One Monte Carlo run (seeding); choice of the number of processes
│   ├── SensetivityAnalysis.py       # One-factor-at-a-time sensitivity analysis, tornado diagrams
│   ├── calibration.py               # Grid-search calibration of onset and diagnosis parameters
│   ├── calibration_params.py        # CalibrationParams: targets, grids, number of runs
│   ├── test_params.py               # Params dataclasses of all checks and analyses
│   ├── verification.py              # Verification and validation tables for the thesis
│   ├── scenario_statistics.py       # Statistical comparison of scenarios (paired t-test, Holm, Wilcoxon)
│   ├── scenario_dynamics_figures.py # Four-panel dynamics figure of each scenario (thesis section 3.2)
│   ├── factorial_analysis.py        # 2 × 2 × 2 factorial experiment: direct test of the hypothesis
│   ├── hypothesis_statistics.py     # Statistics of the factorial experiment: t-tests, ANOVA, TOST
│   ├── assortativity_analysis.py    # Wahlund effect: minority share × assortativity
│   ├── two_way_analysis.py          # Screening coverage × PGT uptake (heat map)
│   ├── programme_timing.py          # Late start / closure of the programme; carriers vs patients
│   ├── closed_village.py            # Closed village: do the disease and the carriers disappear?
│   ├── economic_analysis.py         # Costs of screening + PGT, cost per prevented case (reads saved runs)
│   └── plot_style.py                # Common colours, labels and layout of all figures
│
├── tests/
│   └── test_verification.py         # 15 automated verification and validation tests
│
├── real_data_validation_scenario.py # Comparison with the Ministry of Health registry (after FMFmodel.py)
├── preprocessing_data.py            # Preparation of the registry data
│
├── birth_rate_full_1950_2125.csv    # Crude birth rate by year (official 1950–2024, UN projection after)
├── death_rate_full_1950_2125.csv    # Crude death rate by year
├── fertility_rate_full_1950_2125.csv# Total fertility rate by year (fertility report only)
├── age_structure_1950.csv           # Age structure of the 1950 population
├── age_fertility_dist.csv           # Age-specific fertility
└── FMF_data2.csv                    # Ministry of Health registry of FMF, 2012–2024
```

Output folders (`scenario_*`, `runs_50k_20/`, `comparison_*`, `sensitivity_scenario_*`, `results_scenario_*`, `calibration/`, `verification/`, `factorial_analysis/`, `assortativity_analysis/`, `two_way_analysis/`) are created by the scripts; see [Output files](#output-files).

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

`pytest` is optional: the tests also run as a plain script.

Run the scripts from PyCharm with **Run**, not **Debug** — the debugger slows the parallel processes down considerably.

---

## Reproducing the thesis

Every table and figure of chapters 2–3 comes from one script. Commands are run from `thesis/src` unless stated otherwise.

| Thesis | What | Command | Scale |
|---|---|---|---|
| 2.5, Table 6 | Calibration | `python calibration.py`, then `python calibration.py refine` | 50,000 × 3 per cell (refine: 20) |
| 2.6, 3.1, Table 7 | Verification and validation tables | `python verification.py` | 50,000 × 5 |
| 2.6 | Automated tests | `python tests/test_verification.py` (from `thesis/`) | 50,000 × 3 and 5,000 |
| 3.1–3.3, Tables 9, 11–15, Figures 4–7, 9–10 | Three scenarios at full scale | `python FMFmodel.py scenarios` | 1,347,200 × 3 |
| 3.1.3, Table 10, Figures 1–3 | Comparison with the registry | `python real_data_validation_scenario.py` (from `thesis/`) | reads the full-scale runs |
| 3.2, Figures 4–6 | Dynamics figures | `python scenario_dynamics_figures.py` | reads the full-scale runs |
| 3.3, Figure 8 | Statistical comparison of scenarios | `python FMFmodel.py scenarios --out runs_50k_20 --population 50000 --runs 20`, then `python scenario_statistics.py ..\runs_50k_20\statistics ..\runs_50k_20` | 50,000 × 20 |
| 3.4, Table 16, Figure 11 | Sensitivity analysis | `python FMFmodel.py sensitivity` (redraw: `python FMFmodel.py sensitivity-plots`) | 134,720 × 5 per value |
| 3.5, Table 17, Figure 12 | Factorial experiment | `python factorial_analysis.py`, then `python hypothesis_statistics.py` | 50,000 × 10 per cell |
| 3.6, Table 18, Figure 13 | Assortative marriage | `python assortativity_analysis.py` | 50,000 × 10 |
| 3.7, Tables 19–20, Figure 14 | Two-way analysis | `python two_way_analysis.py` | 50,000 × 5 per cell |
| additional | Late start and closure of the programme; carriers vs patients | `python programme_timing.py` | 50,000 × 20 per variant |
| additional | Closed village of 100–1,000 people (genetic drift, up to 30,000 years; separate simplified model) | `python closed_village.py` | 200 villages per variant |
| 3.8, Tables 21–22 | Economic evaluation | `python economic_analysis.py` | reads the full-scale runs |

Scripts that end in "statistics" or "figures" make no new runs: they read saved results and take seconds.

---

## Running the model

### Scenarios

```bash
cd thesis/src
python FMFmodel.py                     # scenarios, comparisons and sensitivity analysis
python FMFmodel.py scenarios           # scenarios and comparisons only
python FMFmodel.py sensitivity         # sensitivity analysis only; scenario results are kept
python FMFmodel.py sensitivity 2 3     # sensitivity analysis for Scenarios 2 and 3 only
python FMFmodel.py plots               # redraw the comparison plots from saved yearly medians
python FMFmodel.py sensitivity-plots   # redraw the tornado diagrams from saved indices
```

Optional flags for the scenarios:

| Flag | Meaning |
|---|---|
| `--out FOLDER` | write scenarios and comparisons to `FOLDER` (relative to `thesis/` or absolute). The folder must be new or empty, so older results are never overwritten. With `plots`, redraw the plots of that folder |
| `--population N` | starting population (default `ModelParams.initial_population_size`, 1,347,200) |
| `--runs N` | Monte Carlo runs per scenario (default `ModelParams.num_runs`, 3) |

Example used for the statistics of section 3.3:

```bash
python FMFmodel.py scenarios --out runs_50k_20 --population 50000 --runs 20
```

> ⚠️ Without `--out`, a full run **deletes** `scenario_1..3`, `comparison_all_scenarios`, `comparison_results_sc*` (and `sensitivity_scenario_*` unless the mode is `scenarios`) in `thesis/`. The `sensitivity` mode deletes only the `sensitivity_scenario_*` folders it recomputes. Copy previous results elsewhere if you need them.

What happens for each scenario:
1. `num_runs` Monte Carlo runs are executed **in parallel processes**; the main process also runs one *detailed* simulation (seed 0, identical to run 0 of the ensemble) for the text reports.
2. Medians and the spread between runs are computed for every year → `yearly_median_1950_2125.csv`. With 3 runs the 2.5–97.5 percentile band is effectively the min–max range; on the plots it is labelled "размах между прогонами".
3. Text reports are written (calibration, alleles, fertility, screening, PGT, biologics).

Then the three scenarios are compared on common plots.

### Run time and memory

Time and memory grow linearly with the population. The number of parallel processes is chosen automatically from the number of CPU cores and the **free** memory (`run_optimized.choose_workers`; the estimate is ≈ 14 KB per starting agent plus 150 MB per process). The environment variable `FMF_MAX_WORKERS` sets the number of processes by hand. Closing other programs before a full run makes it faster.

A full-scale run of the three scenarios takes several hours; the sensitivity analysis a few more hours. Runs at 50,000 agents take minutes per run.

| Where | Setting | Default |
|---|---|---|
| `ModelParams.py` | `initial_population_size` | 1,347,200 |
| `ModelParams.py` | `num_runs` (Monte Carlo runs per scenario) | 3 |
| `FMFmodel.py` | `SENSITIVITY_POPULATION_SIZE` | 134,720 (10 %) |
| `FMFmodel.py` | `SENSITIVITY_TARGET_YEAR` | 2124 |
| `FMFmodel.py` | `SENSITIVITY_RUNS_PER_VALUE` | 5 |

### Settings of the other scripts

The settings of the checks and analyses are not inside the scripts: the scale (agents, runs), years, grids, test thresholds and published values for comparison are in `src/test_params.py`, one dataclass per script (`VerificationParams`, `VerificationTestParams`, `TwoWayParams`, `AssortativityParams`, `FactorialParams`, `HypothesisStatsParams`, `ScenarioStatsParams`); the calibration settings are in `src/calibration_params.py` (`CalibrationParams`). Each script creates one object and passes it to its functions and worker processes, so a changed value (e.g. `TwoWayParams(population=20_000)`) reaches every process. Command-line arguments (agents, runs) override the defaults:

```bash
python two_way_analysis.py 20000 2       # quick trial, too noisy for conclusions
python factorial_analysis.py plot        # redraw tables and plots from saved runs
python assortativity_analysis.py plot
```

The model's own parameters stay in `ModelParams.py`.

---

## Scenarios

All scenarios are **identical until 2010** (`intervention_start_year`): before that year every scenario uses the historical values of Scenario 1. With the same random seed the three scenarios give identical results up to 2009, so any difference after 2010 is caused by the interventions alone.

| Parameter | Scenario 1 | Scenario 2 | Scenario 3 | Meaning |
|---|---|---|---|---|
| `ethnic_assortativity` | 0.85 | 0.75 | 0.55 | Share of people choosing a partner of their own ethnic group (target value) |
| `use_screening` | no | yes | yes | Genetic screening of couples from 2010 |
| `screening_coverage` | 0 | 0.6 | 0.8 | Share of couples offered screening (once per couple) |
| `screening_efficiency` | 0 | 0.3 | 0.8 | Sensitivity: share of high-risk couples (and patients) detected |
| `use_pgt` | no | yes | yes | PGT available from 2018 (only to couples detected by screening) |
| `pgt_uptake` | 0 | 0.5 | 0.85 | Share of detected high-risk couples choosing IVF with PGT |
| `pgt_efficiency` | 0 | 0.5 | 0.85 | Probability that a PGT cycle succeeds |
| `fertility_recovery` | 0.5 | 0.85 | 0.95 | Share of the disease-related fertility loss removed by effective treatment |
| `bio_access_prob` | 0 | 0.05 | 0.15 | Yearly probability that a colchicine-resistant patient gets biologics |

Assortativity moves from the historical to the scenario value **gradually over 30 years** after 2010 (`social_transition_years`); treatment parameters switch in 2010. The ethnic composition is not a scenario parameter: it follows from births, marriages and migration.

**Status of the scenarios.** Scenario 1 describes what actually happened in Armenia in 2010–2024: there was no mass carrier screening, and PGT for monogenic diseases was done in isolated cases. Scenarios 2 and 3 are counterfactual: what prevalence would be if a programme had started in 2010. Therefore calibration and the registry comparison use Scenario 1. Scenario 2 is the upper bound of what current practice can give: in a Yerevan cohort of FMF patients undergoing IVF, couples themselves declined PGT, so the real uptake is probably below 0.5.

---

## Results

### Two age groups for prevalence

Prevalence is computed for two groups, each with its own purpose:

- **All ages** — everything compared with real data (calibration, registry, underdiagnosis), because the epidemiological estimate (0.547 %) and the registry refer to the whole population.
- **0–49 years** — the effect of interventions (scenarios, sensitivity, factorial, two-way, assortativity). PGT changes only the genotypes of children born after 2018. In the 0–49 group they become a noticeable share within a few decades and the whole group by the late 2060s, and most new cases arise there. In all ages the same effect is diluted by people born before PGT and becomes visible 20–30 years later.

The choice does not change the conclusion: by 2124 Scenario 3 reduces prevalence by 40 % at 0–49 and by 38 % at all ages. Unless stated otherwise, prevalence below means 0–49 years.

### Scenarios at full scale

1,347,200 agents × 3 runs per scenario. Effects are paired by seed (common random numbers): run *k* of Scenario 2 or 3 is compared with run *k* of Scenario 1, averaged over the 5 years up to the given year; the range is over the 3 pairs.

**Prevalence of FMF, 0–49 years (thesis Table 14)**

| Year | S1 | S2 vs S1 | S3 vs S1 |
|---|---|---|---|
| 2024 | 0.501 % | −0.7 % (−2.2 … +1.8) | −1.6 % (−2.0 … −0.8) |
| 2050 | 0.482 % | −2.4 % (−4.6 … +0.5) | −16.8 % (−17.6 … −16.3) |
| 2070 | 0.472 % | −4.6 % (−6.4 … −2.2) | −35.0 % (−36.6 … −33.8) |
| 2124 | 0.467 % | −6.0 % (−8.5 … −3.5) | −39.9 % (−40.1 … −39.4) |

**Prevalence, all ages:** S3 −8 % by 2050, −16 % by 2070, −38 % by 2124; S2 −6 % by 2124.

- In S3 the decline is steepest until the late 2060s and then nearly flat: by ≈ 2068 everybody aged 0–49 was born in the PGT era. After that the slow decline follows the lower frequency of mutant alleles.
- S1 itself declines slowly (0.503 % in 2024 → 0.467 % in 2124, −7 %): population ageing and weak selection against patients. The scenario effects are measured against S1 and do not include this trend.
- **Share of M/M genotypes** (two mutations, whole population): S3 −17 % by 2050, −29 % by 2070, −58 % by 2124; S2 −10 % by 2124.
- **M694V homozygotes:** S3 −59 % by 2124; S2 −2 … −8 %.
- **Prevented affected births** (cumulative 2018–2124, absolute numbers for Armenia): S3 12,175 (11,827–12,428), about 114 per year; S2 1,348 (1,337–1,356). For every prevented affected birth there are about four births after PGT — the Mendelian expectation for two carriers.
- Population is practically the same in all scenarios (2.63–2.64 million in 2124): PGT changes the genotype of the child, not the number of births.

**Genotypes among patients, 0–49 years (thesis Table 15)**

| | Kriegshäuser et al., 2018 (4 mutations) | S1, 2124 | S2, 2124 | S3, 2124 |
|---|---|---|---|---|
| Heterozygotes (N/M) | 33.21 % | 34.2 % | 36.3 % | **54.8 %** |
| Compound heterozygotes | 49.76 % | 48.7 % | 46.6 % | 32.9 % |
| M694V homozygotes | 11.76 % | 12.0 % | 12.1 % | 8.3 % |
| Other homozygotes | 5.26 % | 5.1 % | 5.1 % | 3.9 % |

PGT selects N/N and N/M embryos, so it prevents disease with two mutations but not disease in heterozygotes. In S3 the share of heterozygotes among patients rises from 33.6 % (2024) to 54.8 %: this is a floor that screening with PGT cannot remove — a limit of the strategy, not of the model. Clinical services remain necessary.

### Statistics (20 runs × 50,000 agents)

See [Statistical comparison of scenarios](#statistical-comparison-of-scenarios). In short: S3 differs from S1 significantly from 2030 for M/M (7.0 ± 1.5 p.p.) and from 2050 for prevalence 0–49; by 2124 the reduction is 43.4 ± 2.5 p.p. (prevalence) and 59.4 ± 1.6 p.p. (M/M), Holm-adjusted p < 10⁻¹⁷, Cohen's d 8.3 and 17.6. S2 is significant for M/M from 2100 (8.2 ± 4.2 p.p. by 2124); its effect on prevalence 0–49 (5–7 p.p.) is significant after Holm correction only in 2080 and 2090.

### Other analyses

| Analysis | Main result |
|---|---|
| Sensitivity (S3) | Coverage, PGT uptake and screening sensitivity have nearly equal indices (−0.72 … −0.76): they act as a product. Reduction ≈ 0.73 × coverage × sensitivity × uptake |
| Factorial 2³ | Main effect of screening + PGT on M/M by 2124: 58.3 ± 2.0 p.p.; lower assortativity 1.0 ± 1.2 p.p. (p = 0.09); better treatment −0.3 ± 2.4 p.p. (p = 0.79). The hypothesis is confirmed |
| Assortative marriage | The effect cannot exceed the minority share (Wahlund effect); with ≈ 2 % minorities in Armenia it is negligible |
| Two-way | For −25 % by 2070 (sensitivity 0.8) coverage × uptake must be ≥ 0.5; with uptake below 50 % the target is unreachable even at full coverage |

---

## How the model works

### Agents

An agent is one person with: sex, age, ethnic group (Armenian / Other), two *MEFV* alleles, partner and children, onset age, severity, colchicine resistance, diagnosis and treatment status. Five alleles are modelled: N and the four most frequent pathogenic mutations in Armenia — M694V, V726A, M680I, R761H. They form five genotype classes: N/N, heterozygote (N/M), compound heterozygote, M694V homozygote, other homozygote.

The set of mutations was checked against ClinVar (export of 2026-12-06): all four are pathogenic / likely pathogenic with agreement between laboratories. E148Q, K695R, A744S and P369S have conflicting interpretations and are not modelled; M694I is pathogenic but rare in Armenia.

### Initial population (1950)

- 1,347,200 agents with the 1950 age structure.
- Ethnicity 88 % Armenian / 12 % Other (`founder_ethnic_distribution`, from the 1959 census).
- Armenians get two *MEFV* alleles drawn from the 1950 allele frequencies (`allele_frequencies`: N 0.90427, M694V 0.0437, V726A 0.0292, M680I 0.0192, R761H 0.00363); others are N/N and receive mutations only through mixed marriages.
- Every founder "lives" the years before 1950 (onset of symptoms, incidental diagnosis), so the 1950 population already contains patients.
- Couples and families are formed: a man marries within his ethnic group with probability 0.85; children are assigned to mothers 18–45 years older and inherit genotype and ethnicity from their parents. After the genotype is replaced, the child's clinical history is drawn again.

### Yearly loop (1950–2124)

For every living agent, in this order:

**1. Ageing and death.** Age +1. The **number** of deaths in the year equals the official crude death rate × population. Age weights (infants 2.0, 1–14 years 0.15, 15–44 0.3, 45–64 1.2, 65+ from 2.5 rising to 6.5 at 85) decide only **who** dies; the base probability is rescaled every year so that the expected number of deaths matches the official rate. Nobody lives beyond `max_age_limit` (85); these deaths are counted within the official number. The infant weight has no effect in the current results: age is increased before the death check, so the weight for age 0 is never used (see [Limitations](#assumptions-and-limitations)).

**2. Onset of symptoms** (agents with at least one mutation and no symptoms yet). Yearly probability `onset_prob` × age multiplier (1 under 25, 0.3 for 25–39, 0.03 from 40):

| Genotype class | Yearly onset probability (under 25) | Severity mild / moderate / severe | Colchicine resistance |
|---|---|---|---|
| Compound heterozygote | 2.93 % | 0.2 / 0.4 / 0.4 (with M694V); 0.4 / 0.4 / 0.2 (without) | 6 % (with M694V); 1.5 % |
| M694V homozygote | 2.16 % | 0.1 / 0.3 / 0.6 | 15 % |
| Other homozygote | 1.28 % | 0.6 / 0.3 / 0.1 | 1.5 % |
| Heterozygote | 0.049 % | 0.6 / 0.3 / 0.1 | 1.5 % |

Severity and **innate** colchicine resistance are drawn once at onset; resistance shows only in patients on colchicine. The multiplier 0.03 after 40 reflects that late onset is rare (≤ 3.4 % in the Armenian cohort).

**3. Diagnosis** (symptomatic, not yet diagnosed). Three channels:
- **screening** (Scenarios 2–3, from 2010): probability `screening_coverage × screening_efficiency`;
- **systemic clinical diagnosis** (from 1990): `P = min(0.98, max(0, β·(t − t₀))) · k_age · k_sev`, with β = `diagnosis_slope` = 0.0012 and t₀ = 1985.86 (calibrated); k_age 1.3 for children ≤ 18, 0.8 for adults; k_sev 1.5 for severe, 0.6 for moderate and mild forms;
- **incidental finding**: 0.8 % per year (10 times lower for mild forms), in any year.

**4. Treatment.** Diagnosed patients receive colchicine, but not before **1972** (`colchicine_start_year`). Resistant patients can receive **biologics** with yearly probability `bio_access_prob` (from 2010).

**5. Migration** (until 2024). See [Migration](#migration).

After the loop over agents:

**6. New couples.** Single men 18–60 look for a partner among single women 18–45; the yearly probability is max(0.1, 0.3 − 0.01·(age − 25)). With probability A(t) (assortativity of the year) the man chooses a woman of his own group, otherwise any woman. Siblings cannot marry.

**7. Births.** A woman 18–45 with a living partner can give birth if at least 2 years have passed since her last birth. The **number** of births equals the official crude birth rate × population. A woman's weight = age-specific fertility × penalty for the number of children (1.0 for the 1st and 2nd, 0.8 for the 3rd, 0.4 for the 4th, 0.1 after) × fertility φ. A symptomatic woman loses a share 0.3 of fertile years; effective treatment removes a share r = `fertility_recovery` of this loss: φ = 1 − 0.3·(1 − r).
   - **Inheritance:** the child's genotype is drawn once by Mendel — one random allele from each parent. Ethnicity is inherited: a child of a mixed couple takes the father's or the mother's group with probability ½.
   - **Screening and PGT** (Scenarios 2–3): every couple is offered screening once with probability `screening_coverage`. If both partners carry a mutation (high-risk couple), screening detects it with probability `screening_efficiency`; this is drawn once per couple. From 2018 a detected couple decides once, with probability `pgt_uptake`, to use IVF with PGT. Couples where both partners have two mutations are not referred (every embryo would be affected). A PGT cycle succeeds with probability `pgt_efficiency`: then a randomly chosen clinically healthy embryo (N/N or N/M) is transferred; if it fails, there is no birth that year and the couple can try again later.
   - Couples without PGT have children naturally. **The model contains no termination of pregnancy and no refusal of an affected child.**

**8. Statistics** of the year are collected (see [Metrics](#metrics-what-each-column-means)). Row *Y* of the results is the state at the **end** of year *Y*.

### Random numbers and reproducibility

Run *k* of every scenario uses the same seed *k* (`run_optimized.seed_for_run`). Since scenarios are identical before 2010, this is the method of **common random numbers**: differences between scenarios reflect the interventions, not chance, and few runs are needed to compare scenarios. The seed of every run is stored in the `seed` column; the same seed gives the same result in any process.

---

## Migration

The model reproduces the official birth and death rates. Without migration its population would differ from the censuses: 13–19 % lower in the 1970s and 14–18 % higher in the 2010–2020s. Net migration is therefore reconstructed for each ethnic group by the **residual method** (`migration.py`):

- anchors — population at the **start** of the year and the Armenian share: 1950 (estimate), censuses 1959, 1970, 1979, 1989 (USSR), 2001, 2011, 2022 (Armenia), and the Armstat estimate for 1 January 2024 (`ModelParams.population_anchors`);
- between two anchors a group changes by natural growth at the model's own rates plus migration chosen so that the next anchor is reached;
- within a period the net migration is spread evenly over the years, except the emigration peak of Armenians in 1992–1994 (Arutyunyan & Gambaryan, 2024) and the outflow of other groups in 1988–1993 (`migration_year_weights`);
- the rate is per 1,000 people of the group, so it works at any model scale;
- emigrants are 16–62 years old and leave with their partner; immigrants (up to 62) are copies of random residents of their group; migrants do not differ by genotype;
- **no migration after 2024**: the forecast follows the UN birth and death rates only.

The share of Armenians rises from 88 % to 98 %, which slightly increases the frequency of mutant alleles (9.24 % in 2010 vs 8.43 % in 1950).

---

## Calibration

### Targets (Scenario 1)

| Metric | Model | Target | Source |
|---|---|---|---|
| Prevalence of FMF, **all ages**, mean 2012–2024 | 0.552 % | 0.547 % | Epidemiological estimate (Amaryan et al., 2024) |
| Compound heterozygotes among patients | 48.6 % | 49.76 % | Kriegshäuser et al., 2018 |
| Heterozygotes among patients | 33.6 % | 33.21 % | Kriegshäuser et al., 2018 |
| M694V homozygotes among patients | 12.5 % | 11.76 % | Kriegshäuser et al., 2018 |
| Other homozygotes among patients | 5.3 % | 5.26 % | Kriegshäuser et al., 2018 |
| Heterozygotes among **diagnosed** patients, 2024 | 29.2 % (runs 22.3–34.6 %) | 33.21 % | Kriegshäuser et al., 2018 |
| Registered patients, % of population, 2012 / 2018 / 2024 | 0.175 / 0.217 / 0.259 | 0.175 / 0.206 / 0.246 | Ministry of Health registry |

Values: Scenario 1, mean of 3 full-scale runs; heterozygotes among diagnosed — 20 runs × 50,000 agents. Genotype shares of the cohort are recomputed to the model's four mutations: mutations not in the model (E148Q, P369S, A744S, K695R, F479L, M694I) count as the normal allele, and 524 patients without model mutations are excluded. The heterozygote share among diagnosed stays below the target: the mild-form diagnosis multiplier already equals the moderate one and cannot be higher.

**Why Scenario 1.** The calibrated parameters are the same in all scenarios, so one calibration is enough. Scenario 1 describes the real conditions of 2010–2024. Calibrating on Scenario 2 would attribute to disease parameters an effect of screening that did not exist. The choice hardly matters anyway: before 2024 Scenarios 1 and 2 do not differ (prevalence 0.7 ± 5.3 %, M/M 0.1 ± 2.3 % in 2024), because PGT starts in 2018 and affects only children born afterwards.

### Procedure (`calibration.py`)

Grid search on Scenario 1. Every cell is run several times with the same seeds; the error of a cell is the root-mean-square relative deviation from the targets, and the cell with the smallest error is chosen.

| Stage | Parameters | Targets |
|---|---|---|
| 1. Onset | `onset_prob` of the four genotype classes, 108 cells × 3 runs | prevalence all ages 2012–2024 (0.547 %); genotype shares among patients |
| 2. Diagnosis | `diagnosis_slope` (zero year fixed) × mild-form multiplier, 35 cells | registered patients 2012–2024; heterozygotes among diagnosed (33.21 %) |
| 2a. Refined | `diagnosis_slope` in steps of 0.00005, 20 runs per cell | same as stage 2; chosen β = 0.0012 |

With 3 runs per cell the best single cell of stage 1 is partly luck. Each output is therefore fitted by a quadratic regression on the four `onset_prob` values (response surface, R² 0.74–0.92), and the optimum is searched on a fine grid inside the original range. Check runs (24 × 50,000) then gave 0.531 % instead of 0.547 %, so all four values were multiplied by 1.03. Calibration was done on the model with migration.

```bash
cd thesis/src
python calibration.py                    # both stages
python calibration.py onset 20000 2      # stage 1 only, quick trial
python calibration.py surface            # stage 1 optimum from the saved grid, no new runs
python calibration.py diagnosis          # stage 2 only
python calibration.py refine             # stage 2 refined
```

The script only reports the best values; they are copied into `ModelParams.py` by hand.

---

## Verification and validation

The checks follow the usual scheme for simulation models (Sargent, 2013; for agent-based models, ODD and TRACE, Grimm et al.):

| Stage | Question | Where |
|---|---|---|
| Verification | Does the code do what was intended? | `tests/test_verification.py`, `verification/table_verification.csv` |
| Calibration | Which parameters were fitted, to which data? | [Calibration](#calibration), `verification/table_calibration_vs_validation.csv` |
| Validation | Does the model match data it was *not* fitted to? | census population, first-time registrations, age of onset |
| Uncertainty | How robust are the conclusions? | spread between runs, statistics, sensitivity, factorial and two-way analyses |

### Verification (50,000 agents × 5 runs; all checks pass)

| Check | Model | Expected |
|---|---|---|
| Negative control (all founders N/N): patients / carriers 1950–2024 | 0 / 0 | 0 / 0 |
| Hardy–Weinberg, 2024: agents with two mutations | 4,621 | 4,593 (N·q²), +0.6 % |
| Hardy–Weinberg, 2024: M694V homozygotes | 934 | 939 (N·q²), −0.6 % |
| Allele frequencies 1950 → 2024 | M694V +7.7 %, V726A +8.5 %, M680I +6.5 %, R761H +5.5 % | rise due to the change of ethnic composition (Armenians 88 % → 98 %) |
| Birth and death rates vs official, 1951–2024 | mean error 2.2 % / 2.5 % | < 5 % |
| Scenarios 1 and 3 with the same seed before 2010 | identical | identical |
| Children born after PGT with two mutations | 0 | 0 |

N is the model population in 2024 and q the total frequency of the four mutant alleles; both numbers are sums over the 5 runs. The PGT check tests the embryo-selection logic; diagnostic errors of PGT are not modelled.

### Demography (population at the start of the year, millions; thesis Table 9)

| Year | Model | Natural growth by official rates | Real population |
|---|---|---|---|
| 1970 | 2.48 | 2.10 | 2.49 |
| 1989 | 3.28 | 2.85 | 3.30 |
| 2011 | 2.99 | 3.31 | 3.02 |
| 2024 | 3.00 | 3.47 | 3.04 |
| 2050 | 3.12 | 3.61 | — |
| 2124 | 2.65 | 3.93 | — |

The deviation from every census 1959–2022 and from 1 January 2024 is at most 1.2 %. Results are stored at the **end** of each year, while censuses refer to the start of a year, so census year *Y* is compared with model row *Y* − 1. The model population peaks at 3.34 million at the end of 1987.

After ≈ 2070 the model's death rate is higher than the projected one: with `max_age_limit` = 85 a whole 85-year-old cohort dies every year on top of the projected deaths. From 2064 these deaths alone exceed the projected number in almost every year, so the base probability is zero and nobody dies before the age limit; the population of 2124 is therefore uncertain.

### Validation against the Ministry of Health registry (`real_data_validation_scenario.py`)

Model and registry are compared for 2012–2024, **all ages, whole population** (numerator and denominator always refer to the same group).

| Metric | MAPE | Mean model / registry | Pearson r | Role |
|---|---|---|---|---|
| Registered patients, % of population | 4.7 % | 1.04 | 0.97 | calibration target |
| First-time registrations per year, % of population | 40 % | 0.60 | −0.39 | independent check |

- **Registered patients** grow from 0.176 % (2012) to 0.256 % (2024) vs 0.175 % and 0.246 % in the registry. This was a calibration target, so the fit shows the quality of calibration, not independent validation.
- **First-time registrations** are too low in the model (0.0107 % vs 0.0185 % per year). The two registry series are not consistent with each other: from registered patients and first-time registrations, 6.1 % of registered patients leave the registry every year (0.8–15.4 % in single years). In the model diagnosed patients leave only by death or emigration (1.9 % per year). With the stock calibrated, the model therefore needs fewer new diagnoses. The extra outflow in the registry is most likely deregistration, loss to follow-up and repeated "first-time" registrations.
- Scenarios 2 and 3 give 2.2 and 2.6 times more registered patients than the registry in 2012–2024: real data agree only with Scenario 1, i.e. there was no mass screening.
- **Underdiagnosis:** in 2024 0.554 % of the population (all ages) has symptoms in the model, while 0.246 % is registered: about **56 %** of symptomatic patients are not registered (1 − 0.246 / 0.554). Compared with the model's own diagnosed patients (0.259 %), it is about 53 %, so the estimate is robust.

### Validation: age of onset (Kriegshäuser et al., 2018)

Model: diagnosed patients alive in 2016 (the cohort covers 2005–2016).

| Metric | Model | Article |
|---|---|---|
| Mean age of onset, onset < 40 years | 11.5 ± 0.6 | 11.86 |
| Onset before 10 / before 20 years | 47 % / 82 % | ≈ 60 % / ≈ 90 % |
| Onset ≥ 40 years | 0.4 % | ≤ 3.4 % (upper bound) |
| Onset ≥ 40 among M694V homozygotes | 0 % | 1.04 % |

In the article the age of onset comes from the patient's history: when a patient first sees a doctor late in life, earlier mild episodes may be forgotten, which shifts the reported onset to a later age. The published 3.4 % is therefore an upper bound.

### Running the tests

```bash
cd thesis
python tests/test_verification.py        # without pytest
python -m pytest tests -v                # with pytest
```

15 tests (negative control, Hardy–Weinberg, allele stability, demography, identical scenarios before 2010, reproducibility in different processes, PGT children, age of onset), 50,000 agents × 3 runs and 5,000-agent mechanics tests, a few minutes. The thesis tables come from `python verification.py` (from `src`, 50,000 × 5).

---

## Statistical comparison of scenarios

Three full-scale runs are too few for tests: with n = 3 normality cannot be checked and the Wilcoxon test cannot give p < 0.125. The scenarios were therefore also run **20 times with 50,000 agents**, with the same parameters and common random numbers (`runs_50k_20/`).

`scenario_statistics.py` (settings in `ScenarioStatsParams`):

- pairs: S2 vs S1, S3 vs S1, S3 vs S2;
- metrics: prevalence 0–49, share of M/M genotypes, and prevalence at all ages;
- each metric averaged over the 5 years up to a control year: every 10 years from 2020 to 2120, and 2124;
- for every pair, year and metric: one-sided paired t-test (H₀: the reduction is not larger than in the comparison scenario), 95 % CI of the difference, Cohen's d;
- Shapiro–Wilk test of normality and Wilcoxon signed-rank test (with ≥ 5 runs);
- Holm correction within each pair (36 tests: 3 metrics × 12 years);
- year-by-year 5-year moving reduction with 95 % CI; the onset year is the first year from which the reduction differs from zero (p < 0.05, uncorrected) in all later years;
- first of all it checks that the scenarios coincide run by run before 2010.

**Results (thesis section 3.3, Figure 8):**

- Before 2010 the scenarios coincide exactly (zero difference over 60 years).
- 2020: no scenario differs from S1 yet (|difference| ≤ 0.7 p.p., Holm p ≥ 0.34).
- **S3 vs S1:** M/M significant from 2030 (7.0 ± 1.5 p.p.), prevalence 0–49 from 2050 (12.3 ± 3.6 p.p.). By 2070: 34.4 ± 3.4 p.p. (prevalence) and 29.5 ± 1.7 p.p. (M/M); by 2124: 43.4 ± 2.5 and 59.4 ± 1.6 p.p. (Holm p < 10⁻¹⁷, d = 8.3 and 17.6).
- **S3 vs S2:** significant from 2030 (M/M) and 2040 (prevalence); by 2124: 37.6 ± 4.1 and 51.2 ± 3.9 p.p.
- **S2 vs S1:** small and late. M/M significant from 2100 (6.4 ± 3.7 p.p., Holm p = 0.02), 8.2 ± 4.2 p.p. by 2124 (p = 0.009). Prevalence 0–49 is reduced by 5–7 p.p.; this differs from zero without correction in every control year from 2070 (p ≤ 0.02), but after Holm correction only in 2080 and 2090: the spread between runs (± 4–5 p.p.) is comparable with the effect, and 20 runs are not enough to confirm it in every year.
- **All ages:** S3 significant from 2050; by 2070 −15.0 ± 2.2 p.p. (vs 34.4 at 0–49), by 2124 −39.9 ± 2.1 p.p.; S2 −6.1 ± 3.5 p.p. by 2124 (Holm p = 0.025).
- **Onset of the effect** (year by year): S3 from 2021 (M/M), 2036 (prevalence 0–49), 2037 (all ages); S2 from 2065, 2067 and 2072.
- Differences are normal in 101 of 108 tests (Shapiro–Wilk); in all 82 tests where the uncorrected t-test is significant, Wilcoxon also gives p < 0.05.

```bash
cd thesis/src
python scenario_statistics.py ..\runs_50k_20\statistics ..\runs_50k_20
python scenario_statistics.py                 # full-scale runs, results in comparison_all_scenarios/statistics/
```

---

## Sensitivity analysis

The parameters of Scenarios 2 and 3 are not measured for Armenia; they are assumptions about how a programme could work. The sensitivity analysis checks that the conclusions do not depend on the chosen numbers.

- **Method:** one-factor-at-a-time. Each parameter takes 5 values over its range while the others keep their scenario values: assortativity 0.5–0.95; screening coverage and sensitivity 0–0.9; PGT uptake and PGT efficiency 0–0.95; `fertility_recovery` 0.3–1.0 (S1) and 0.5–1.0 (S2, S3).
- **Scale:** 134,720 agents (1:10), 5 runs per value.
- **Outcome:** prevalence 0–49 in 2124 (screening from 2010 and PGT from 2018 act over generations).
- **Index S** = slope × (x_max − x_min) / y_base, where the slope comes from a linear regression over all runs: the relative change of the outcome when the parameter goes through its whole range (S = −0.5 means −50 %). 95 % CI and p-values with Holm correction within each scenario; `*` = p < 0.05 after correction.
- Scenario 1 analyses only assortativity and `fertility_recovery`.

**Results (thesis Table 16)**

| Parameter | S1 | S2 | S3 |
|---|---|---|---|
| `screening_coverage` | — | −0.12 * | −0.76 * |
| `pgt_uptake` | — | −0.18 * | −0.75 * |
| `screening_efficiency` | — | −0.24 * | −0.72 * |
| `pgt_efficiency` | — | +0.03 | +0.16 * |
| `ethnic_assortativity` | −0.02 | −0.02 | +0.01 |
| `fertility_recovery` | +0.03 | +0.03 | −0.01 |

- The three links "offer a test → detect the high-risk couple → the couple accepts PGT" matter equally, so they act as a **product**: reduction ≈ 0.73 × coverage × sensitivity × uptake. S3: 0.73 × 0.8 × 0.8 × 0.85 ≈ 0.40 (model −40 %); S2: 0.73 × 0.6 × 0.3 × 0.5 ≈ 0.07 (model −6 %). The coefficient 0.73 is close to the share of patients with two mutations (66.8 %), the only ones PGT prevents.
- S2 is weak because of one bottleneck, sensitivity 0.3: the weakest link limits the whole chain. With uptake 0.2 the rule gives 2–3 %, with 0.1 about 1 %.
- PGT efficiency has a small **positive** index: a failed cycle means no birth that year, not an affected birth; higher efficiency only adds children of carrier couples, two thirds of whom are N/M, and heterozygotes are sometimes ill.
- Assortativity and `fertility_recovery` are not significant in any scenario.

Output in `sensitivity_scenario_N/`.

---

## Factorial experiment: testing the hypothesis

Hypothesis: genetic screening and counselling with PGT, under reduced assortative marriage, reduce the frequency of vulnerable FMF genotypes more than better access to pharmacotherapy.

In Scenarios 2–3 all interventions change together, so their contributions cannot be separated. `factorial_analysis.py` switches three factors on and off in all 2³ = 8 combinations on top of Scenario 1; "on" values are those of Scenario 3, so all three together equal Scenario 3:

| Factor | Off (Scenario 1) | On (Scenario 3) |
|---|---|---|
| Better treatment | `fertility_recovery` 0.5, biologics 0 | 0.95, 0.15 |
| Screening + PGT | none | coverage 0.8, sensitivity 0.8, PGT uptake 0.85, PGT efficiency 0.85 |
| Lower assortativity | 0.85 | 0.55 |

Outcomes: share of M/M genotypes and prevalence 0–49, averaged over 2061–2070 and 2115–2124; every cell is compared with the Scenario 1 run with the same seed. 50,000 agents × 10 runs per cell.

**Direct test (thesis Table 17):** "screening + PGT + lower assortativity" vs "better treatment"

| Year | Outcome | Screening + PGT + lower assortativity | Better treatment | Difference, p.p. |
|---|---|---|---|---|
| 2070 | M/M | −28.0 % | −0.1 % | 27.8 ± 2.1 |
| 2070 | Prevalence 0–49 | −32.8 % | −0.4 % | 32.4 ± 4.9 |
| 2124 | M/M | −59.5 % | −0.8 % | 58.7 ± 4.1 |
| 2124 | Prevalence 0–49 | −43.0 % | −2.8 % | 40.1 ± 8.4 |

**Statistics (`hypothesis_statistics.py`, no new runs):**
- one-sided paired t-tests with Holm correction over the 4 checks: all significant (p ≤ 10⁻⁶), Cohen's d 3.4–10.3; Shapiro–Wilk p = 0.05–0.99; Wilcoxon gives the same result (p = 0.001, the minimum possible with 10 runs);
- **three-way ANOVA** of the 2³ design with run as a block: screening + PGT explains 88–97 % of the variation (partial η² 0.92–0.98); every other effect and interaction ≤ 0.3 %;
- main effects on M/M by 2124: screening + PGT 58.3 ± 2.0 p.p. (p < 10⁻⁴⁰), lower assortativity 1.0 ± 1.2 p.p. (p = 0.09), better treatment −0.3 ± 2.4 p.p. (p = 0.79); all interactions not significant (p = 0.12–0.96);
- **equivalence test (TOST)** with margin ± 5 p.p.: the main effects of better treatment and lower assortativity are practically zero in all 8 checks (p = 10⁻⁶–0.046);
- **number of runs:** with 10 runs the half-width of the 95 % CI is 2.1–8.4 p.p. against differences of 28–59 p.p.
- "Better treatment + screening + PGT" vs "better treatment": screening adds 26.9 p.p. (2070) and 56.8 p.p. (2124) to the reduction of M/M even when treatment is already improved.

The hypothesis is confirmed. Pharmacotherapy treats patients but does not change which genotypes are born.

```bash
cd thesis/src
python factorial_analysis.py             # 50,000 agents × 10 runs, ~40–60 min
python hypothesis_statistics.py          # results in factorial_analysis/statistics/
```

---

## Assortative marriage: why its effect is small in Armenia

Assortative marriage does not change allele frequencies; it changes only the share of homozygotes (Wahlund effect). If a minority of share *w* carries no mutations and the majority has frequency *q*, the share of M/M genotypes is (1 − *w*)·*q*² when marriages stay within groups and ((1 − *w*)·*q*)² under full mixing. **The largest possible reduction from lowering assortativity equals the minority share *w*.** In Armenia this was 12 % in 1959, 7 % in 1989 and 2 % in 2011 and 2022; the model reproduces this decline through migration.

Assortativity *a* is the share of people who look for a partner of their own group; the others choose at random. The share of mixed marriages of the majority is therefore (1 − *a*)·*w*.

`assortativity_analysis.py`: minority share 2–50 % × assortativity after 2010 of 0.85 or 0, paired runs, reduction of M/M by 2124 (50,000 agents × 10 runs; this analysis runs without migration so that the minority share stays fixed):

| Minority share | Model, % (± 95 % CI) | Ceiling at the group frequencies of 2124, % |
|---|---|---|
| 2 % | −2.2 ± 5.1 | 0.6 |
| 5 % | 3.6 ± 4.0 | 1.8 |
| 10 % | 4.6 ± 5.8 | 4.0 |
| 20 % | 4.8 ± 5.8 | 9.2 |
| 30 % | 13.2 ± 9.6 | 15.0 |
| 50 % | 32.1 ± 4.3 | 28.8 |

- The model agrees with the ceiling over the whole range, so the mechanism is implemented correctly.
- The real ceiling is below *w*: over a century mutations enter the minority through mixed marriages, and group frequencies converge.
- At the Armenian minority share (≈ 2 %) the effect cannot be distinguished from zero — this explains the negative result for assortativity in the sensitivity analysis and the factorial experiment.

---

## Two-way analysis: screening coverage × PGT uptake

The two parameters a health programme controls are screening coverage (organisation, funding) and PGT uptake (counselling, access to IVF). `two_way_analysis.py` runs a 5 × 5 grid of them (0.2 … 1.0 each):

- everything else is Scenario 1, so the map shows the effect of the programme only;
- technology fixed at the Scenario 3 level: screening sensitivity 0.8, PGT efficiency 0.85;
- outcome: reduction of prevalence 0–49 vs Scenario 1, averaged over 2066–2070, paired by seed;
- target: −25 % by 2070 (about two generations after PGT appeared);
- 50,000 agents × 5 runs per cell; half-width of the 95 % CI in a cell 3–13 p.p.

**Reduction of prevalence by 2070, % (thesis Table 19)**

| Coverage | Uptake 20 % | 40 % | 60 % | 80 % | 100 % |
|---|---|---|---|---|---|
| 20 % | +3 | −1 | +1 | −4 | −10 |
| 40 % | −1 | −8 | −15 | −18 | −20 |
| 60 % | −1 | −15 | −15 | −24 | −28 |
| 80 % | −9 | −16 | −22 | −33 | −42 |
| 100 % | −10 | −13 | −29 | −44 | −52 |

- The product rule holds over the whole grid: reduction ≈ 0.50 × coverage × uptake, or ≈ 0.63 × coverage × sensitivity × uptake (R² = 0.95); residuals lie within the cell CIs.
- A weak link is not compensated by a strong one: coverage 100 % with uptake 20 % gives only −10 %.
- **The target −25 % by 2070 needs coverage × uptake ≥ 0.5** (e.g. 80 % × 63 % or 70 % × 71 %). With uptake below 50 % it is unreachable even at full coverage.

**Minimal coverage for the target (thesis Table 20)**

| PGT uptake | Grid of the model | Product rule |
|---|---|---|
| 20 % | not reached | unreachable (≈ 250 % needed) |
| 40 % | not reached | unreachable (≈ 125 % needed) |
| 60 % | 100 % | 83 % |
| 80 % | 80 % | 62 % |
| 100 % | 60 % | 50 % |

---

## Economic evaluation

`economic_analysis.py` (settings and prices in `EconomicParams`, `test_params.py`) makes no new runs: it applies Armenian prices of 2025 to the full-scale runs of Scenarios 2 and 3 (health-system perspective, costs discounted at 3 % to 2010; 0 % and 5 % as checks; 1 USD ≈ 360 AMD).

- **Tests:** both partners of every couple offered screening; couples ≈ births / TFR, so tests ≈ 2 × coverage × births / TFR (the model stores only the share of screened people among the living). Price 40,000 AMD per person (13-mutation panel; range 25,000–60,000).
- **IVF + PGT-M cycles:** a cycle costs 3.88 million AMD (IVF 1.43 + drugs 0.73 + PGT-M test 1.0 + biopsy 0.18 per embryo × 4; range 3.24–4.97). The model's PGT success (0.5 / 0.85) is optimistic, so cycles = births after PGT / live-birth rate per cycle (30 %; range 20–40 %, HFEA 2014–2016: 19–38 %).
- **Outcomes:** prevented births with an M/M genotype; years lived with FMF symptoms averted (Scenario 1 minus Scenario N, all ages, summed over years).

| | Scenario 2 | Scenario 3 |
|---|---|---|
| People tested, million | 2.67 | 3.55 |
| IVF + PGT-M cycles, thousand | 16.6 | 152.9 |
| Prevented M/M births | 1,348 | 12,175 |
| Programme cost (discounted), billion AMD | 50 (31–82) | 203 (127–371) |
| Share of cost spent on tests | 67 % | 22 % |
| Cost per prevented M/M birth, million AMD | 142 (89–233) | 62 (39–113) |
| Cost per year without symptoms, million AMD | 7.2 * | 5.0 (3.1–9.1) |

\* very uncertain for Scenario 2: averted patient-years differ strongly between runs.

- Scenario 3 needs about 13 cycles per prevented M/M birth; Scenario 2 is 2.3 times more expensive per prevented case because, with sensitivity 0.3, most tests do not lead to PGT.
- The programme would pay for itself through averted treatment only if a patient-year of treatment cost ≥ 2.2 million AMD (undiscounted) or 5.0 million AMD (3 %); colchicine costs about 20,000 AMD a year and is free for patients in Armenia. The programme is justified by the disease it prevents, not by savings.
- **Cost per year of health (DALY).** A year with symptoms counts as a fraction of a lost healthy year (disability weight 0.1–0.3, an assumption: no published weights for FMF). Benchmarks: < 1 GDP per capita per DALY — very cost-effective, < 3 — cost-effective (Armenia, 2024: 8,556 USD, World Bank).
- **Targeted variants (Scenario 3, base prices, 3 %):**

  | Variant | Cost, billion AMD | Per prevented M/M birth, million AMD | Per DALY, GDP per capita |
  |---|---|---|---|
  | Full programme | 203 | 61.9 | 5.4–16.2 |
  | Sequential testing (second partner only if the first is a carrier) | 185 | 56.2 | 4.9–14.7 |
  | State pays tests + counselling, couples pay IVF + PGT-M | 26 | 8.0 | 0.7–2.1 |

  Sequential testing cuts tests from 3.55 to 2.08 million; in Scenario 2, where tests are two thirds of the cost, the cost per case falls from 142 to 103 million AMD.
- **Conclusion:** state-funded IVF + PGT for FMF is above the usual thresholds; testing and counselling, with IVF + PGT as the family's informed choice, are within them.
- Genetic counselling (one consultation per identified couple, 15,000 AMD, an assumption) is < 0.1 % of the cost.
- Not included: biologics, amyloidosis and other complications, productivity. All of them would increase the benefit, so the cost per case and per DALY are conservative (upper) estimates.

Output in `economic_analysis/`: `economic_summary.csv`, `economic_report.txt`.

## Transfer to other populations

The model is a general framework: inheritance, onset, diagnosis and interventions are the same for any population, and everything specific to Armenia is a parameter (demography and migration, mutation spectrum and frequencies, onset probabilities, diagnosis rate, ethnic structure of marriages). **The numbers cannot be transferred without new data and recalibration**, but two rules give rough estimates:

1. **Product rule.** The effect of a screening + PGT programme by the end of the century ≈ k × coverage × sensitivity × uptake, where k is close to the share of patients with two mutations. With the Scenario 3 programme:

   | Population | Two mutations, % of patients with mutations | Estimated reduction |
   |---|---|---|
   | Armenia (model) | 66.8 | 36–40 % (model: 40 %) |
   | Turkey, children, 8 centres, 2022 | ≥ 54.0 | 29–32 % |
   | Palestine, children, 2023 | 49.6 | 27–29 % |
   | Lebanon, 2025 | 42.4 | 23–25 % |

   Lower bound with k = share of two-mutation patients, upper bound with the Armenian correction factor 1.09. All three cohorts count E148Q as a mutation; patients without mutations would lower the effect further.

2. **Wahlund ceiling.** Lowering assortativity cannot reduce M/M by more than the minority share: ≈ 13–15 % at 30 % minority, ≈ 30 % at 50 %. In ethnically mixed countries it may matter; in homogeneous ones it is negligible.

Data needed to adapt the model: population by year with migration, birth and death rates, age structure, ethnic composition and marriage structure, mutation frequencies in healthy people, prevalence of FMF, genotype structure of patients, age of onset, registry data, and the parameters of the programme. Consanguineous marriages are not modelled and would need a separate module.

---

## Metrics: what each column means

The model stores two groups of metrics. **Compare numerators and denominators from the same group only.**

| Column | Definition | S1, 2024 |
|---|---|---|
| `prevalence_total_pct` | patients with symptoms / population, **0–49 years** | ≈ 0.50 % |
| `total_affected`, `diagnosed`, `on_colchicine`, `undiagnosed_symptomatic` | numbers of people, **0–49 years** | |
| `diagnosed_pct` | diagnosed / patients with symptoms, 0–49 years | 42 % |
| `*_in_affected_pct` | genotype shares among patients with symptoms, 0–49 years | |
| `hetero_in_diagnosed_pct` and other `*_in_diagnosed_pct` | genotype shares among diagnosed patients | ≈ 29 % |
| `m694v_homo_absolute` | M694V homozygotes with symptoms, 0–49 years | |
| `true_prevalence_genetic` | agents with two mutations (M/M) / population, all ages | ≈ 0.85 % |
| `carrier_frequency_pct` | carriers of one mutation / population, all ages | ≈ 16.7 % |
| `prevalence_all_ages_pct` | patients with symptoms / population, **all ages** | 0.554 % |
| `affected_all_ages`, `diagnosed_all_ages`, `carriers_all_ages` | numbers of people, all ages | |
| `diagnosed_all_ages_pct` | diagnosed / population, all ages — **compared with the registry** | 0.259 % |
| `new_diagnoses`, `new_diagnoses_pct` | diagnosed for the first time this year (all ages) | |
| `diagnostic_coverage` | diagnosed / patients with symptoms, all ages | |
| `population_total`, `arm_count`, `emigrants`, `immigrants` | population, Armenians, migrants of the year | |
| `prevented_births_total` (`prevented_fmf_births`) | cumulative births that would have been affected without PGT | |
| `pgt_attempts`, `pgt_births`, `pgt_eligible_but_declined` | PGT cycles, births after PGT, detected couples that declined | |
| `children_healthy / _carrier / _affected` | cumulative births by genotype of the child | |
| `mendel_<couple type>_<status>_pct` | Mendelian check on natural (non-PGT) births | |
| `scenario`, `run_id`, `seed` | scenario name, run number, random seed | |

All values are at the **end** of the year in the `year` column.

---

## Output files

### `scenario_N/` (from `FMFmodel.py`; with `--out`, inside that folder)

| File | Content |
|---|---|
| `monte_carlo_all_runs.csv` | All metrics for every year and every run |
| `yearly_median_1950_2125.csv` | Median, 2.5–97.5 % and quartiles over runs for every year |
| `monte_carlo_summary.csv` | Ensemble in 2024: mean, 95 % CI, comparison with targets |
| `scenario_N_yearly_analysis_summary.txt` | Year-by-year medians of key metrics |
| `scenario_N_calibration_check.txt` | Genotype calibration check |
| `scenario_N_allele_report_calibration.txt` | Allele frequencies and drift |
| `scenario_N_final_report_detailed.txt` | Final summary of the detailed run |
| `scenario_N_fertility_impact.txt` | Fertility, treatment and resistance |
| `report_scenario_N_2124.csv` | Agent-level snapshot of the detailed run |
| `scenario_N_screening_efficiency.txt` | Screening (Scenarios 2–3) |
| `scenario_N_pgt_detailed_report.txt` | PGT use and its effect (Scenario 3) |
| `scenario_N_biologics_report.txt` | Resistant patients and biologics (Scenario 3) |

### `comparison_all_scenarios/`

The three scenarios on one plot: `all_scenarios_prevalence_with_zones.png`, `all_scenarios_prevented_cases.png`, genotype shares among patients (`*_in_affected_pct.png`), `all_scenarios_m694v_homo_*.png`, `all_scenarios_affected_all_ages.png`, `all_scenarios_carriers_all_ages.png`; dynamics figures `dynamics_scenario_N.png` (from `scenario_dynamics_figures.py`).

### `comparison_results_sc1_sc2/`, `_sc1_sc3/`, `_sc2_sc3/`

Pairwise comparisons: `comparison_prevalence_total_pct.png`, `comparison_on_colchicine.png`, `comparison_prevented_births_total.png`, `comparison_m694v_homo_in_affected_pct.png`.

### Statistics of scenarios (`runs_50k_20/statistics/` or `comparison_all_scenarios/statistics/`)

| File | Content |
|---|---|
| `scenario_pre_intervention_check.csv` | Largest difference from S1 before 2010 (must be 0) |
| `scenario_tests.csv` | Every pair × year × metric: reductions, difference, CI, t, p, d, Shapiro–Wilk, Wilcoxon, Holm p, conclusion |
| `scenario_effect_by_year.csv`, `.png` | Year-by-year reduction with 95 % CI (thesis Figure 8) |
| `scenario_effect_onset.csv` | Year from which the effect is stably different from zero |

### `sensitivity_scenario_N/`

`sensitivity_results.csv` (all runs), `sensitivity_indices.csv` (S, CI, p, Holm, R², elasticity), `sensitivity_report.txt`, `sensitivity_metadata.json`, `tornado_<metric>.png`.

### From `real_data_validation_scenario.py`

| Path | Content |
|---|---|
| `results_scenario_N/figures/model_validation_scenario_N.png` | Registered patients: model vs registry |
| `results_scenario_N/figures/model_validation_new_cases_scenario_N.png` | First-time registrations |
| `results_scenario_N/figures/underdiagnosis_scenario_N.png` | All symptomatic patients in the model vs registered |
| `results_scenario_N/tables/validation_table_scenario_N.csv` | Model and real values by year |
| `results_scenario_N/statistics/validation_metrics_scenario_N.csv` | MAPE, model/registry ratio, Pearson r |
| `validation_all_scenarios/underdiagnosis_panels_2x2_final.png` | Underdiagnosis in the three scenarios |

### `verification/` (from `verification.py`)

CSV files use `;` and UTF-8 with BOM, so they open correctly in Russian Excel; all tables are also in `verification_tables.xlsx`.

| File | Content |
|---|---|
| `table_verification.csv` | Verification checks with pass / fail |
| `table_onset_validation.csv` | Age of onset and genotype shares vs Kriegshäuser et al., 2018 |
| `table_calibration_vs_validation.csv` | Which data were used for calibration and which for validation |
| `table_results_by_year.csv` | Negative control and Armenia by year |
| `table_parameters.csv`, `table_penetrance*.csv`, `table_comparison_with_literature.csv` | Parameters, penetrance, comparison with published data |
| `verification_raw_runs.csv`, `cohort_snapshots.csv` | Raw data of all runs |

### Other analyses

| Folder | Files |
|---|---|
| `calibration/` | `onset_grid.csv`, `onset_surface_fit.csv`, `onset_surface_optimum.csv`, `diagnosis_grid.csv`, `diagnosis_refined_grid.csv`, error surfaces (`*.png`), raw runs |
| `factorial_analysis/` | `factorial_cells.csv`, `factorial_main_effects.csv`, `factorial_hypothesis.csv`, `factorial_cells_2070.png`, `factorial_cells_2124.png`, `factorial_raw_runs.csv` |
| `factorial_analysis/statistics/` | `hypothesis_tests.csv`, `anova.csv`, `equivalence.csv`, `runs_ci_width.csv`, `runs_ci_width.png` |
| `assortativity_analysis/` | `assortativity_effect.csv`, `assortativity_effect.png`, `assortativity_raw_runs.csv` |
| `two_way_analysis/` | `two_way_heatmap.png`, `two_way_grid.csv`, `minimal_coverage.csv` |

---

## Parameters

Every number used by the model is defined in `src/ModelParams.py`, grouped and commented with its source: scenario, time, run, demography, ethnic structure, migration, genetics, clinic, diagnosis.

| Group | Parameters |
|---|---|
| Time | `systemic_diagnosis_start_year` 1990, `colchicine_start_year` 1972, `screening_start_year` 2010, `pgt_start_year` 2018, `intervention_start_year` 2010, `social_transition_years` 30 |
| Run | `initial_population_size` 1,347,200, `num_runs` 3 |
| Demography | `max_age_limit` 85, `birth_cooldown` 2, reproductive ages 18–45 (women) and 18–60 (men looking for a partner), `children_penalty`, partnership probability, death age weights (the numbers of births and deaths come from the official rates) |
| Ethnic structure | `founder_ethnic_distribution` 0.88 / 0.12 |
| Migration | `use_migration`, `population_anchors` (1950–2024), `migration_year_weights`, emigrant ages 16–62, immigrant ages ≤ 62 |
| Genetics | `allele_frequencies` (Armenians, 1950) |
| Clinic | `onset_prob` by genotype class, onset age multipliers (0.3 from 25, 0.03 from 40), `severity_weights_*`, `resistance_prob_by_genotype`, `disease_fertility_penalty` 0.3 |
| Diagnosis | `diagnosis_slope` 0.0012, `diagnosis_intercept` −2.38303 (zero year 1985.86), `diagnosis_min_prob` 0, `diagnosis_max_prob` 0.98, child / adult multipliers 1.3 / 0.8, `diagnosis_severity_multiplier` 0.6 / 0.6 / 1.5, `diagnosis_incidental_prob` 0.008 (× 0.1 for mild forms) |

Values that change over time follow one rule for the whole model: `assortativity_at(year)`, `fertility_recovery_at(year)`, `bio_access_at(year)` (historical values before 2010, scenario values after). `ModelParams.from_dictionary()` builds parameters for the sensitivity analysis and switches PGT on only together with screening.

---

## Assumptions and limitations

- **Migration** is set by net balances per ethnic group between census anchors, not by individual decisions; migrants do not differ by genotype. **There is no migration after 2024**, so the forecast depends only on the UN birth and death rates, which are uncertain themselves.
- **Age limit 85:** after ≈ 2070 deaths exceed the projected rate.
- **Four mutations only** (M694V, V726A, M680I, R761H); E148Q and rare variants are not modelled. No de novo mutations.
- **The Other group carries no *MEFV* mutations in 1950.**
- **Penetrance is set by genotype class**, not by allele, and is fitted to the genotype structure of Armenian patients. Amyloidosis and other complications are not modelled.
- **A diagnosis is for life:** no deregistration. The model therefore reproduces the stock of registered patients but gives fewer first-time registrations than the registry (ratio 0.60).
- **Calibration data are limited:** one patient cohort, one epidemiological estimate of prevalence and a 13-year registry.
- **Scenario parameters** (coverage, uptake, efficiency) are assumptions. Termination of pregnancy, refusal to have a child, natural conception after failed PGT cycles and changes of reproductive behaviour under known risk are not modelled. Diagnostic errors of PGT are not modelled.
- **Partial response and pseudo-resistance** to colchicine are included only in aggregate through `fertility_recovery`; only innate resistance (~5 % of diagnosed patients) is explicit. Resistance affects fertility and access to biologics only.
- **Mortality by age is simplified.** The age weights are an assumption, not taken from a life table; the infant weight is not applied; after ≈ 2064 nobody dies before 86. The number of deaths follows the official rate until then. Mortality does not depend on the disease and is the same in all scenarios.
- **Widowed agents do not form new couples**; the total number of births still follows the official rate.
- **Runs:** full-scale results use 3 runs per scenario; the statistics of scenarios (20 runs), sensitivity, factorial, assortativity and two-way analyses use smaller populations (50,000–134,720 agents). The small effect of Scenario 2 on prevalence (5–7 %) is confirmed after correction for multiple comparisons not in every control year; more runs would be needed to estimate it year by year.
- **Economic evaluation** uses constant 2025 prices of one clinic and counts only tests, IVF + PGT-M cycles and colchicine.
- **Transfer to other populations** needs their own data and recalibration; the estimates in [Transfer to other populations](#transfer-to-other-populations) are rough.

---

## Using the model from Python

Run from `thesis/src`.

```python
import dataclasses
import random

import numpy as np

from FMFmodel import load_demographic_data
from GenerationSimulation import GenerationSimulation
from ModelParams import ModelParams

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
