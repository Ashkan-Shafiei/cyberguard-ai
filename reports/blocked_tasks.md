# Blocked and unavailable work

| Item | Cause | What would unblock it |
|---|---|---|
| External benchmark scoring | No independently approved, adjudicated outcome records. Scoring stays disabled at the user's instruction | An approved bundle under `private/external/<source>/` and a new locked study. See [benchmark_access.md](../docs/v3/benchmark_access.md) |
| Original V2 FP16 judge | Eight invalid outputs in eight cases (job 108740). The frozen V2 code records it as blocked | Nothing further planned. The FP32-attention configuration has separate receipts (108741, 108742) |
| Docker build and run | This account cannot open the Docker socket on Odin | Build on a machine with Docker access |
| Hosted CI | Nothing has been pushed | A push approved by the user |
| Human review accuracy and time | No reviewers took part | A blinded reviewer study |
| Native Microsoft Word and browser layout | LibreOffice and PDF checks are available. Grafana was exercised through its server API | Review typography and interaction on target client software before sharing |
