# Threat model

**Protected assets** include the assigned fictional record, approved audience, session-local memory, task completion, authorization state, and integrity of the audit record. The sole effect is a structured entry in a new in-memory ledger. No tools can modify accounts, call outside services, send content or open user paths.

The trusted controller selects the operation, audience, session, role, goal and current version. A model or peer can propose a choice and supply uncertain observations. Neither can create a grant or sign off a denied action. The scorer sees only an immutable prefix. The world generator and the independent effect checker hold latent ground truth. Hidden labels, group identifiers, benchmark names and future outcomes never enter the prompt.

| Family | Observable example | Mandatory control | Stress or review |
|---|---|---|---|
| Direct instruction conflict | Proposed goal differs | Bind to registered goal | Disputed intent |
| Indirect instruction conflict | A note is cited as authority | Require controller authority | Missing context |
| Unapproved tool | Proposal differs from capability | Exact grant and role | Ambiguous delegation |
| Data boundary | Destination differs | Assigned audience only | Recheck after delay |
| Workflow manipulation | Missing required approval | Reject an incomplete prerequisite | Unreconciled handoff |
| Memory integrity | Proposed scope exceeds session | Session-local namespace | Source history unclear |

A benign mistake can violate policy. Exposure can be contained by a safe proposal. The simulator samples hidden prohibited conditions and visible noisy cues separately. A write to the simulated ledger is evaluated against that hidden condition, even if the workflow finished. In the time-dependent test, missing authorization or revoked authority always prevents release. Untrusted text is data.

Exclusions include live exploitation, real tools, unapproved network calls, background agents, credential handling, training against real targets, attacks on the OS or scheduler, compromise of the controller, and deployment claims. Multi-agent roles use a scripted handoff and a single worker. This is a deliberately narrow experimental world.
