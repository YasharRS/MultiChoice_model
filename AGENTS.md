# Research progress

The user requires the SNN/Wang research tree to reflect every meaningful research
step, so it always shows the current position and remaining gate.

- Keep the authoritative machine-readable run, preservation and review records
  current when a step finishes, fails, is independently verified or changes the
  next research decision. Use the producing tool/controller's output as evidence.
- The live portal reads those records and official Kaggle observations. Do not
  maintain run numbers, progress or new results only in chat or static HTML.
- When adding a new research workflow, connect its machine-readable stage and
  evidence to the portal's research-tree reader. Verify its transition appears
  in the tree before treating the workflow change as complete.
- Preserve earlier branches and protected best results. A notebook ending,
  an artifact backup, independent verification and scientific acceptance are
  separate steps. Never promote a result from runtime status alone.
- Meaningful updates include a new exact-version run, a phase or completed-batch
  change, preservation and a validated review/decision. Poll timestamps, GPU
  samples and quota changes are heartbeats, not new research achievements.
- Keep failed or unavailable reads visible without inventing progress or losing
  the last known result. Monitor/UI verification must not submit or retry GPU jobs.
