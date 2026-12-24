# Limitations

## What the results cannot show

- **Real-world security.** Every task, label and outcome comes from one simulator.
- **Human performance.** A review holds the proposal and does nothing else. No reviewer took part, so review accuracy and time are unknown.
- **External validity.** Five public benchmarks were pinned and hash-checked. None was scored, because no independently approved outcome records exist.
- **Agent autonomy.** The actor and judge pick from fixed options. Long free-form trajectories were not tested.

## What could bias them

- The rule scores and the generator were written within the same project, so the features fit the simulator unusually well.
- Two test notes duplicate training notes. Text was the weakest supervised view, which limits the likely effect.
- The judge channel had almost no signal. Some of what B5 calls disagreement is judge noise.
- The two autoencoders did not converge within their epoch cap.
- Ranking diagnostics, linear contributions, the performance ceiling and all comparisons of B4 or B7 with B0 were added after the test labels were opened.
- The B4 and B5 interval is narrow because their decisions almost coincide. It does not rule out an effect in settings where the rankings diverge.

## What was not run

- Docker build and run. This account cannot reach the Docker daemon on Odin.
- Hosted CI and browser layout. The Grafana server and its data queries passed a local API test. Nothing has been pushed.
- MLflow. The project uses hashed receipts and a CSV registry instead.
- Microsoft Word was unavailable. LibreOffice rendered the editable file to 13 nonempty pages. The separate PDF has 11 pages. Pagination can vary with the installed fonts.
