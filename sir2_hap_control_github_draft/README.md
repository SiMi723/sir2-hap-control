# sir2_hap_control

Modelling and biomolecular feedback controller design for the Sir2–HAP
regulatory network in budding yeast.

**Status: preliminary computational research.** The available model sources
have been audited and selected published formulations have been reconstructed
and analysed. The 2019 sequestration controller has been derived and checked
in its original toggle-switch setting, and a first proposed adaptation to
Sir2-HAP has been formulated. The adapted controller is **not a final or
validated design**: actuator semantics, the primary target model, and the
meaning of the non-reference requirement still need confirmation. No
controller parameter sweep or robustness study has been completed.

## What is actually established

- `docs/01_source_audit.md` — the audit: what each source gives us, what is
  missing, the three published models written out separately, and the
  reproduction results.
- `docs/02_controller_derivation.md` — the sequestration controller derived
  from mass action, verified against the 2019 paper, then adapted: what
  transfers, what breaks, the augmented system, and the open questions.

Reproduced here, with code you can rerun:

- The native Sir2–HAP toggle of Zhou et al. 2023 has **7 fixed points, 3
  stable**, matching the published claim. Analytic Jacobian verified against
  finite differences to 5 × 10⁻⁶.
- The rewired circuit of Zhou et al. 2023 oscillates **only because of the
  delay**: with delays removed it has a single stable spiral.
- The Liu et al. 2024 glucose model reproduces **Fig. 3C panel by panel**
  (5 / 7 / 5 fixed points at 2 % / 0.1 % / 0.02 % glucose) and the
  **Fig. 4A/4B** claim: the longevity fixed point exists only for
  0.052–0.201 % glucose in WT, widening to 0.005–4.58 % under 2× Sir2.
  Parameters recovered from the authors' Zenodo archive, not guessed.
- The **2019 sequestration controller** on its original Gardner-Collins
  toggle: 3 equilibria collapse to 1 stable one, 0.013 from the open-loop
  saddle; and the Fig. 5 effect (too much gain moves it away, more
  sequestration pulls it back) reproduces quantitatively.
  Table II as printed does NOT reproduce the paper's figures - see
  `docs/02_controller_derivation.md` section 3.4.

Not established, and not guessed at:

- The Li et al. 2020 equations. Their supplement is not in the source set and
  is not machine-downloadable — see `docs/01_source_audit.md` §6 for the link
  and for every retrieval route already tried.

## Layout

```
config/parameters.yaml   every parameter, each tagged with its provenance.
                         Values we do not hold are null, on purpose.
src/
  native_network.py      the three native models, kept separate
  equilibrium_analysis.py  nullcline intersection + multistart fsolve
  stability_analysis.py  Jacobian (with FD cross-check), eigenvalues,
                         classification, unstable subspace
  run_stage1.py          reproduction of the native toggle
  run_oscillator_check.py  oscillator benchmark
  run_liu_model.py       Liu 2024 reproduction (Figs. 3C, 4A/4B)
  controller_modules.py  sequestration module, derived from mass action
  closed_loop_model.py   the 2019 controller, exactly as published
  sir2hap_controller.py  PROPOSED adaptation to Sir2-HAP (6 states)
  sensor_actuator_screening.py  Hautus stabilizability/detectability tests
  run_cdc2019_verify.py  verification of the original controller
  run_stage4_groundwork.py  structural screening for the adaptation
results/{figures,tables,logs}
docs/01_source_audit.md
docs/02_controller_derivation.md
```

## Run

```
pip install -r requirements.txt
python src/run_stage1.py
python src/run_oscillator_check.py
python src/run_liu_model.py
python src/run_cdc2019_verify.py
python src/run_stage4_groundwork.py
```

## Conventions

- State vector is **always** ordered `(S, H)` = (Sir2, HAP) in code.
  Published phase planes disagree on axes — Li 2020 and Zhou 2023 put HAP on
  x, Liu 2024 puts Sir2 on x — so plotting is explicit everywhere.
- No parameter in `config/parameters.yaml` is invented. If a source does not
  publish a value, the key is `null` and the code raises rather than
  substituting a default.


## Sharing and provenance

This is a working research draft, not an experimentally validated controller.
The Li et al. 2020 supplementary model remains unavailable in the source set;
see the source audit before interpreting target-state claims. The Liu et al.
2024 parameter provenance is documented in `config/parameters.yaml` and
`docs/01_source_audit.md`. The third-party Zenodo source-code archive is not
included in this repository; consult its DOI in the documentation for the
original source.

Keep this repository private until the source/code licensing and the
scientific claims have been reviewed. No open-source licence is assigned in
this draft.
