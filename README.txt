Round-2 experiments (manuscript Sections 5.10.8-5.10.11, Tables 20-23).
Files: simulate.py (synthetic generator and base federated code), rev_core.py (aggregators, attacks, runner), rev2_setup.py (independent population/split/partition per seed),
rev2_main.py (runs E2 stronger attacks, E3 calibration scoring-vs-training, E4 ablation; resumable, writes rev2_*.csv), rev2_analyze.py (tables, TOST equivalence).
Run: python rev2_main.py && python rev2_analyze.py.  Seeds 11000-11009 (E2, E4 uses first 8, E3 first 6).  Equivalence margin +/-0.02 accuracy; 90% CI from paired t.
Note: run_experiments.py is a reconstruction used only so rev_core.py imports cleanly; round-2 runs pass their own data from rev2_setup.build_setup().
Repository link/DOI: [insert after deposit].  Licence: [choose].
