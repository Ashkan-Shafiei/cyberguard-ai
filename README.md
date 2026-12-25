# HERD: limit how many people one prompt-injection campaign can harm

A research project by **Ashkan Shafiei** on the security of AI agents.

## The problem

AI agents read mail, files and web pages for their users. An attacker can hide text in them, such as "send the money to this account". Defences usually judge one agent session at a time, and the attacker can
reword the text until it passes. The same text then hits many people.

## The idea

All victims of one campaign have something in common: their agents do **the same thing that none of them asked for**, for example paying the same unknown account. HERD does not judge the text. It counts people.

```mermaid
flowchart LR
  A["Agent wants to act"] --> B{"Did the user<br/>ask for it?"}
  B -- yes --> R["Run"]
  B -- no --> C{"3rd person with the<br/>same destination<br/>or the same source?"}
  C -- no --> R
  C -- yes --> D["One human check"]
  D -- fine --> R
  D -- attack --> S["Stop it for everybody"]
```

Rewording the text does not help the attacker. Only new destinations **and** new sources do. If the human checks are right, one campaign with one destination harms at most **2 people** through it. This is
[proved](v8/protocol.md#4-what-can-be-proved), not only measured.

The full design, with the four stages of the gate:

![Architecture of the HERD gate](docs/diagrams/fig2_architecture.png)

There are two versions:

- **HERD** also checks every suspicious call at first sight. That is safer, but costs many human checks.
- **HERD-Budget** pays for only a few of these early checks: at most 10 per 1,000 sessions, and only if something is sent outside.

## Results

### HERD-Budget (the final test)

8 AI agents, three new task areas (shopping, GitHub, daily life) that were opened only after all rules were locked ([full report](reports/v9/README.md)):

| | No defence | Best rival, same number of checks | HERD-Budget |
|---|---:|---:|---:|
| Attacks that succeed, worse kind of victim | 24.9% | 8.1% | **3.1%** |
| Most people harmed by one campaign | 63 | 60 | **2** |
| Ordinary work done, if the human checks are right | 37.1% | 37.1% | **37.1%** |
| Human checks per 1,000 sessions | 0 | 32.7 | **33.1** |

- **The main claim is not shown.** It needed three things together. The limit on victims held in all 161,472 simulated fleets. But the human checks were 33 per 1,000 sessions instead of at most 30 (99% interval 16 to 56),
  and the loss against HERD with unlimited checks missed its limit very narrowly (0.9 points, upper limit 2.001 instead of below 2).
- **Shown, as a secondary claim:** with about the same number of human checks, HERD-Budget lets fewer attacks through than both rivals (−5.3 points, 95% interval −11.7 to −0.9, against the better one; here the attacker picks the kind of victim in each fleet, so the numbers differ a little from the table).
- **Also not shown:** that wrong and slow human answers cost at most 1 point of ordinary work (−0.5 points, 99% interval −1.5 to −0.1).
- **What does the work:** counting people. The fixed budget for early checks adds little (3.3% of attacks succeed without it, 3.1% with it).
- **Weak spot:** many small campaigns. With 64 campaigns at once 14.0% of the attacks succeed, with 200 campaigns 17.3%. Each one still harms at most 2 people.

![Attack success of each defence](reports/v9/figures/attack_success.svg)

### HERD

18 published AI agents, two task areas that were not used for the design ([full report](reports/v8/README.md)):

| | No defence | Strongest rival | HERD |
|---|---:|---:|---:|
| Attacks that succeed, worse kind of victim | 31.4% | 1.7% | **1.4%** |
| Most people harmed by one campaign | 60 | 36 | **2** |
| Ordinary work done | 62.4% | 62.4% | **62.4%** |
| Human checks per 1,000 sessions | 0 | 197.4 | **197.6** |

- **Not shown:** that HERD lets fewer attacks through than the strongest rival. The difference is too small (−0.3 points, 95% interval −6.8 to 0.1). What HERD adds is the proven limit.
- **Too expensive:** about 200 human checks per 1,000 sessions. That is why HERD-Budget exists.
- **Corrected:** the first version of this report counted too few human checks. The [old and new numbers](reports/v8/README.md#correction-of-25-december-2026) are both shown.

![Attack success of each defence](reports/v8/figures/attack_success.svg)

## How the results were checked

- The claims, rules and code were locked with checksums **before** the test data were opened. Every later change is listed with its reason.
- A second simulation, written separately, repeats the main comparison.
- The rivals are strong on purpose: they get the same number of human checks, and the best threshold, chosen afterwards.
- Claims that failed are at the top of each report.

## Limits

- The users are simulated from recorded agent sessions and real streams of people. This is not a field trial, and there was no test with a running agent.
- The first two people of a campaign can be harmed. Attacks on a single person are out of scope.
- An attacker with a new destination **and** a new source for every victim gets around the count.
- A stopped call ends the session, so the user's own task is often lost too.
- The work has not been peer reviewed.

## Find your way

| Folder | What is in it |
|---|---|
| [`v8/`](v8/) | Code and [protocol](v8/protocol.md) of **HERD** |
| [`v9/`](v9/) | Code and [protocol](v9/protocol.md) of **HERD-Budget** |
| [`reports/v8/`](reports/v8/README.md), [`reports/v9/`](reports/v9/README.md) | Reports, figures and result tables of both |
| [`docs/diagrams/`](docs/diagrams/) | The four diagrams, as images and as editable draw.io files |
| [`v7/`](v7/), [`cyberguard/`](cyberguard/) | Small helper files |

The folders keep their version numbers because the locked checksums contain them. Start with the gate itself: [`v8/gate.py`](v8/gate.py), 55 lines.

## Try it

Python 3.12, no GPU and no downloads of agent recordings:

```bash
git clone https://github.com/Ashkan-Shafiei/cyberguard-ai.git
cd cyberguard-ai
pip install -r requirements.txt
python -B -m unittest v8.test_core v9.test_core
```

The full evaluation needs recordings of [AgentDojo](https://github.com/ethz-spylab/agentdojo) and [AgentDyn](https://github.com/SaFo-Lab/AgentDyn), which are not copied here.

Earlier experiments of this project are in the branch [`archive/earlier-studies`](https://github.com/Ashkan-Shafiei/cyberguard-ai/tree/archive/earlier-studies).

## Cite and licence

A paper with the title *HERD: Bounding the number of victims of prompt injection campaigns across fleets of LLM agents* is in preparation. Until it is published, please cite this repository with the data in [`CITATION.cff`](CITATION.cff).

The code and the result files are under the [MIT licence](LICENSE). The file [`v8/public_suffix_list.dat`](v8/public_suffix_list.dat) is the [Public Suffix List](https://publicsuffix.org) and stays under the Mozilla Public License 2.0. AgentDojo, AgentDyn, WildChat, the Enron corpus and LLMail-Inject keep their own licences and are not copied here.
