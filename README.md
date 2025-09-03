Synthetic Longitudinal Geriatric Cohort: MCA+PCA → Fuzzy C-Means → HMM

This repository contains a single notebook/script that simulates a multi-year patient cohort, projects mixed data (binary comorbidities/medications + continuous labs/demographics) into a low-dimensional representation (MCA + PCA), clusters patient-years using fuzzy c-means, and then fits a Hidden Markov Model (HMM) to study state dynamics over time. It also computes simple interpretability statistics (O/E ratios, exclusivity) and visualizes a state transition matrix.

⸻

TL;DR
	•	Input: Synthetic data for n_individuals=50 across n_years=5 (age, sex, SES, 41 diseases, 89 medications, creatinine).
	•	Representation: PCA(continuous) + MCA(categorical) → 2 + 5 dims.
	•	Clustering: Fuzzy C-Means with n_clusters=8.
	•	Dynamics: Multinomial HMM on (cluster) sequences across years.
	•	Outputs:
	•	  data_all_years with Cluster and HMM State labels
	•	  O/E ratios per state, exclusivity, demographics by state
	•	  Heatmap of the state transition matrix

⸻

Why this pipeline?
	•	Simulation: Quick, reproducible sandbox for longitudinal phenotyping.
	•	Mixed-type reduction: MCA handles high-dimensional categorical (diseases/meds), PCA handles continuous (age, creatinine).
	•	Soft clustering: Fuzzy C-Means preserves membership uncertainty.
	•	Temporal modeling: HMM captures probabilistic transitions between latent health states.

⸻

Environment & Dependencies

Works best in a Jupyter notebook (the code includes !pip install ... cells), but can be run as a script with minor edits.

Python: 3.9–3.12 recommended

Core packages
	•	numpy, pandas
	•	scikit-learn
	•	matplotlib, seaborn
	•	hmmlearn
	•	mca (Multiple Correspondence Analysis)
	•	scikit-fuzzy (skfuzzy)

Install (notebook)

The code already calls:

!pip install hmmlearn
!pip install mca
!pip install -U scikit-fuzzy

Install (script/terminal)

python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install numpy pandas scikit-learn matplotlib seaborn hmmlearn mca scikit-fuzzy


⸻

How to Run

In Jupyter
	1.	Open the notebook and run cells top-to-bottom.
	2.	Figures (e.g., transition matrix heatmap) will display inline; intermediate summaries print to the console.

As a Python script
	1.	Remove the leading ! from the pip install lines or install dependencies beforehand.
	2.	Save as main.py and run:

python main.py



⸻

What the code does (step-by-step)
	1.	Simulate cohort for n_years with:
	•	Demographics:
	•	Age ~ N(78.8, 7.4) clipped to [65, 99]
	•	Sex ∈ {Male, Female} with P(Male)=0.596
	•	Socioeconomic_Status ∈ {1,…,5}
	•	Diseases: 41 binary columns (Disease_1…Disease_41)
	•	Medications: 89 binary columns (Medication_1…Medication_89)
	•	Lab: Creatinine ~ N(1, 0.3)
	•	Derived flags:
	•	Polypharmacy: 1 if ≥5 meds
	•	Multimorbidity: 1 if ≥2 diseases
	2.	Preprocess
	•	Convert Sex, Socioeconomic_Status to categorical
	•	One-hot encode all categorical features for MCA
	3.	Dimensionality reduction
	•	MCA on encoded categorical data → top 5 components
	•	PCA on standardized continuous features (Age, Creatinine) → top 2 components
	•	Concatenate to form the joint embedding (7D)
	4.	Clustering (Fuzzy C-Means)
	•	n_clusters = 8, fuzziness m=2, maxiter=1000
	•	Assign hard cluster by argmax of membership → Cluster column
	5.	Temporal modeling (HMM)
	•	Pivot (ID × Year) cluster labels into per-patient sequences
	•	Fit a MultinomialHMM with n_components = 8
	•	Predict hidden state sequence → State column
	6.	Interpretability stats
	•	State prevalence of diseases/medications vs overall → O/E ratio
	•	Exclusivity: state-weighted share relative to total counts
	•	Demographics by state: mean age; sex distribution
	7.	Visualization
	•	State transition matrix heatmap with seaborn

⸻

Key objects & outputs
	•	data_all_years (pd.DataFrame): one row per patient-year with:
	•	Identifiers: ID, Year
	•	Demographics/Lab: Age, Sex, Socioeconomic_Status, Creatinine
	•	Binary features: Disease_1..Disease_41, Medication_1..Medication_89
	•	Derived: Polypharmacy, Multimorbidity
	•	Results: Cluster (fuzzy c-means hard label), State (HMM)
	•	Printed summaries:
	•	Average age by state
	•	Sex distribution by state
	•	transition_matrix (np.ndarray, shape [n_clusters, n_clusters]):
Row-normalized probabilities of moving From State i → To State j.
	•	Figure: State Transition Matrix heatmap.

⸻

Interpreting the metrics
	•	O/E ratio (state_prevalence / overall_prevalence):
1 ⇒ feature over-represented in that state; <1 ⇒ under-represented.
	•	Exclusivity (state-weighted share / global total):
Higher values indicate a feature is concentrated in that state relative to cohort size.
	•	Transition matrix:
Diagonal strength ⇒ persistence; off-diagonals ⇒ flux between states.

⸻

Configuration knobs (edit in code)
	•	Cohort size & horizon: n_individuals, n_years
	•	Clusters: n_clusters (default 8), fuzziness m, convergence error, maxiter
	•	Representation: number of MCA (N=5) and PCA (n_components=2) components
	•	Thresholds: polypharmacy (≥5), multimorbidity (≥2)
	•	Randomness: np.random.seed(123) and seed parameters for clustering

⸻

Known limitations & notes (read before use)
	1.	Disease generation duplication
The current snippet sets:

diseases = np.array([np.random.binomial(1, p) for p in prob]).reshape(-1, 1) * np.ones((1, 41))

This replicates the same single disease indicator across all 41 disease columns for each person/year. If you intended independent diseases with age-dependent risk, you’ll want to draw per-disease Bernoulli trials (e.g., different logits or multipliers per disease) rather than broadcast a single column.

	2.	HMM input shape (hmmlearn)
MultinomialHMM expects observations as a single categorical sequence (values in [0..n_symbols-1]) with shape (n_samples, 1) (or one-hot) plus sequence lengths when concatenating multiple sequences.
This code uses a wide (n_patients, n_years) matrix without lengths, which isn’t the canonical format. For correctness, typically:
	•	Concatenate all patient sequences into a single vector of length n_patients * n_years with values in 0..(n_clusters-1), reshape to (-1, 1).
	•	Pass lengths=[n_years]*n_patients to fit/predict.
	3.	Small synthetic cohort
n_individuals=50 and n_years=5 are toy-sized; real behavior of MCA/clustering/HMM will differ at scale.
	4.	Interpretability
O/E and exclusivity are simple ratios; treat as exploratory signals, not clinical conclusions.
	5.	Notebook vs script
The !pip install lines require a notebook; remove them when running as a plain script.

⸻

Troubleshooting
	•	ValueError/shape errors in hmmlearn: Likely due to input formatting. See note above on reshaping to (n_samples, 1) and providing lengths.
	•	mca import errors: Make sure the package name is mca (lowercase) and successfully installed in the active environment.
	•	scikit-fuzzy warnings: If clustering does not converge, relax error, increase maxiter, or standardize inputs.
	•	All diseases identical: See limitation #1; adjust the disease generation block.

⸻

Reproducibility
	•	Global seed set via np.random.seed(123) and used in MCA/Fuzzy C-Means/HMM calls where applicable.
	•	For strict reproducibility across platforms, pin versions in a requirements.txt.

Example:

numpy
pandas
scikit-learn
matplotlib
seaborn
hmmlearn
mca
scikit-fuzzy


⸻

Ethical note

The dataset here is synthetic and intended for method prototyping only. Do not use the generated patterns for clinical inference or decision-making.

⸻

Credits
	•	hmmlearn – Hidden Markov Models in Python
	•	scikit-fuzzy – Fuzzy C-Means and fuzzy logic tools
	•	mca – Multiple Correspondence Analysis for categorical data
	•	scikit-learn, NumPy, Pandas, Matplotlib, Seaborn

⸻

License

No license specified by default. 
