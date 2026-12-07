<!-- chapter: ch-02 — mini discuss (learner-requested, after read-only commit)
     deps: [[read]], [[qa]]
-->

# ch-02 — Mini Discuss (2026-12-07, no verdict; chapter recorded read-only)

- **Q1 references vs tokens:** "rollout store" ✓; reason missing → control/data path split (long trajectories through CPU control path), learner also needs sampling log-probs.
- **Q2 grader placement:** banned-word → rollout worker ✓, pairwise LLM judge → problem worker ✓ (teacher restated as isolation vs data-dependency rule). Learner extension: banned-word at problem worker for central reward management (trade-off: later scoring, load).
- **Q3 async cost:** "staleness" ✓, Fig. 4 number missing (6 weight versions 104–124; 7.6 h wait).
- **Follow-up:** deleting banned-word rollouts → "negative feedback cannot be trained" ✓. Learner did not know advantage sign → teacher worked example (qa Q10): deletion also zeroes the positive signal (std = 0).
