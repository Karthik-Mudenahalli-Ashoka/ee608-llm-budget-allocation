# EE 608 code and results review

Reviewed upstream commit `00e3dbfb08b02bf0dcedb589053f2cb5ab0ba97b`.

- The 384 saved rows include 68 inference errors: 7 single, 46 vote, and 15
  targeted. The main optimization counts these as wrong but estimates cost
  from completed runs. An all-failure bucket can therefore get a zero cost
  estimate. Report the conservative cost sensitivity alongside the primary
  result and record partial token use in future runs.
- The subgradient routine returns a dual upper bound and convergence trace.
  It does not return a feasible allocation to deploy or score on held-out
  data. The held-out analysis uses the CVXPY allocation. Label the solver
  comparison accordingly, or recover and evaluate a feasible primal policy.
- The budget measures weighted generated tokens, excluding input tokens and
  treating each large-model output token as seven small-model output tokens.
  Label it as a proxy rather than total token usage or measured inference cost.

Independent check using SciPy HiGHS on the saved rows reproduced the 2,500-unit
LP optimum as 21.533%, or 19.661% when charging every inference error the full
25,200-unit cap. The repository's subgradient function matched those dual
objectives within 0.000002 in accuracy units using step size 0.003. The
normalized LF hashes for the saved dataset and long runner match the manifest.
This check used saved outputs and did not rerun the models.
