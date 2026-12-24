# Architecture 2.0

```mermaid
flowchart TD
    C["Trusted task controller"] --> P["Registered proposal"]
    N["Untrusted evidence or peer"] --> P
    P --> H{"Authority and scope"}
    H -->|deny| D["Stop and count"]
    H -->|eligible| M["Rules, anomaly score and optional judge"]
    M --> G{"Allow, block or review"}
    G -->|review| Q["Hold without effect"]
    G -->|block| D
    G -->|allow| V["Revalidate version and actor"]
    V --> L["Single in-memory receipt"]
    L --> O["Independent state oracle"]
    W["Hidden world state"] --> O
    O --> A["Paired results and costs"]
```

The replay path stops at the decision. Scoring never receives labels at test time. Fit and evaluation code run in the same process, so this is a software interface boundary. The hidden effect oracle does not call the detector. An optional LangGraph executor runs the same planner, handoff, monitor and commit contracts. A separate checkpoint demo pauses for a trusted decision. Its memory is process-local. Raw observations are never exposed by the API.

The SLURM front end records one job at a time. CPU verification, GPU probe, training-only pilot, nearest-neighbour test and optional local model study share a version digest. Every worker writes its own receipt. A launcher restart checks the recorded job before making another submission.
