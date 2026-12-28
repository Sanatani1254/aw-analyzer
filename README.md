# ActivityWatch Desktop App Usage Analyzer

A local-first desktop app usage analyzer built for a hackathon. It reads window and AFK events from a local ActivityWatch server (KDE Plasma / `awatcher`) or generates synthetic demo data, removes idle time, categorizes apps locally, computes focus features, clusters sessions (`k=3`), flags unusual days, highlights distraction triggers, and displays a Plotly-powered Streamlit dashboard.

## Privacy Rules

- Window titles are **never** sent to any external service.
- During development and testing, use **only synthetic data**.
- Keep local labelled examples and exports inside `data/` (gitignored).

## Folder Structure

```text
Project 1/
├── AGENTS.md
├── README.md
├── .gitignore
├── requirements.txt
├── config/
│   ├── settings.yaml
│   └── categories.yaml
├── src/aw_analyzer/
│   └── __init__.py
└── tests/
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Milestones

- [x] **M0**: Setup & hygiene (scaffold, configs, `.gitignore`, `requirements.txt`, venv check)
- [ ] **M1**: `collect` (`awatcher` bucket discovery, AFK filter, synthetic demo generator)
- [ ] **M2**: `categorize` (keyword rules + TF-IDF / Logistic Regression fallback + held-out accuracy)
- [ ] **M3**: `features` (5-min sessions, 04:00 local day boundary, focus features)
- [ ] **M4**: `models` (`KMeans` `k=3`, `IsolationForest` + median/MAD reasons, distraction triggers)
- [ ] **M5**: `pipeline` + Streamlit/Plotly `dashboard`
- [ ] **M6**: Hackathon polish & full test pass
