# ActivityWatch Desktop App Usage Analyzer

A local-first desktop app usage analyzer built for a hackathon. It reads window and AFK events from a local ActivityWatch server (KDE Plasma / `awatcher`) or generates synthetic demo data, removes idle time, categorizes apps and titles locally, computes focus features, clusters sessions (`k=3`), flags unusual days, highlights distraction triggers, and displays a Plotly-powered Streamlit dashboard.

## Folder Structure

```text
Project 1/
├── AGENTS.md                     # Project rules & privacy constraints
├── README.md                     # Setup, usage, formulas, privacy & limitations
├── .gitignore                    # Ignores .venv/, data/, local exports, caches
├── .github/workflows/build.yml   # Linux & Windows CI test + PyInstaller build
├── desktop.py                    # M7: Native desktop launcher (pywebview + Qt on Linux)
├── aw-analyzer.spec              # M7: PyInstaller onedir packaging spec
├── requirements.txt              # Core dependencies
├── requirements-desktop.txt      # Desktop GUI deps (pywebview, PySide6, qtpy)
├── config/
│   ├── settings.yaml             # Host/port, 04:00 boundary, 5-min gap, formulas, k=3
│   └── categories.yaml           # Local keyword rules (incl. KDE Plasma apps)
├── src/
│   └── aw_analyzer/
│       ├── __init__.py
│       ├── collect.py            # M1: awatcher bucket discovery, AFK filter, synthetic generator
│       ├── categorize.py         # M2: keyword rules -> TF-IDF + LogReg fallback
│       ├── features.py           # M3: 5-min sessions, 04:00 workdays, focus features
│       ├── models.py             # M4: KMeans(k=3), IsolationForest + MAD, distraction triggers
│       ├── pipeline.py           # M5: in-memory orchestrator (no disk cache)
│       └── dashboard.py          # M5: Streamlit + Plotly UI (defaults to synthetic demo)
└── tests/
    ├── test_collect.py
    ├── test_categorize.py
    ├── test_features.py
    └── test_models.py
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify everything passes (synthetic data only):

```bash
pytest -v tests/
```

## Starting ActivityWatch & `awatcher` (KDE Plasma)

Demo mode works out of the box with no server running. When you want **Live ActivityWatch** mode on KDE Plasma:

1. Start the local ActivityWatch server (`aw-server` or `aw-server-rust`), listening on `http://127.0.0.1:5600` (configurable in `config/settings.yaml`).
2. Start `awatcher` so window (`type: currentwindow`) and AFK (`type: afkstatus`) buckets are populated on KDE Plasma (Wayland/X11):
   ```bash
   awatcher
   ```
   *(If you installed ActivityWatch via an app bundle or `systemd --user` service, start that service instead and confirm both buckets exist in the local ActivityWatch web UI at `http://127.0.0.1:5600`.)*
3. Bucket discovery in `collect.py` matches by event `type` (`currentwindow`, `afkstatus`), preferring your hostname, `awatcher`, and the most recently updated bucket.

## Starting the Dashboard

```bash
source .venv/bin/activate
streamlit run src/aw_analyzer/dashboard.py
```

- The dashboard **defaults to `Demo (synthetic)`** so live ActivityWatch is never queried on startup.
- Switch the sidebar radio to **`Live ActivityWatch`** only when you want to inspect your own local data.
- Tabs: **Overview** (KPIs, daily stacked categories, top apps, ranked distraction triggers), **Focus & Sessions** (`k=3` cluster cards, scatter plot, box plot), and **Unusual Days** (`IsolationForest` flags, MAD reasons, comparison against median day).

### Optional Local Title Classifier (`labels.csv`)

User config files (`settings.yaml`, `categories.yaml`) and `labels.csv` live in your platform's user app data folder:
- **Linux**: `~/.local/share/aw-analyzer/`
- **Windows**: `%LOCALAPPDATA%\aw-analyzer\`

If a legacy `data/labels.csv` exists in the repo folder, it is copied once to the user app data folder without opening or printing its contents.

In **Live** mode only, if `labels.csv` exists with columns `title,category`:
- Keyword rules in `categories.yaml` always run first.
- Unmatched non-empty titles fall back to a local `TF-IDF` + `LogisticRegression` model trained in memory.
- Normalized duplicate titles are removed **before** the train/test split so the same title never appears in both sets.
- Predictions whose highest class probability is below `categorize.ml_confidence_threshold` (`settings.yaml`) stay `Uncategorized` instead of forcing a guess.
- Held-out accuracy is shown in the sidebar when live mode loads `labels.csv`.

#### Resetting User Config After Default Rules Change

Because `settings.yaml` and `categories.yaml` are copied into your app data folder **only if missing** (so your edits are never overwritten), delete the file you want to reset and relaunch the app:
- **Linux**: `rm ~/.local/share/aw-analyzer/categories.yaml` (or `settings.yaml`)
- **Windows (PowerShell)**: `Remove-Item "$env:LOCALAPPDATA\aw-analyzer\categories.yaml"`

On the next run, the updated bundled defaults will be copied back automatically (your `labels.csv` is untouched).

## Desktop App & Packaging (M7)

Install the desktop dependencies (`pywebview`, `PySide6`, `qtpy`):

```bash
pip install -r requirements-desktop.txt
```

Run as a native desktop window (uses the Qt backend via `PySide6` + `qtpy` on Linux; native WebView2 on Windows):

```bash
python desktop.py
```

- Starts Streamlit on `127.0.0.1` on an OS-assigned free port and stops it cleanly when the window closes.
- Defaults to **`Demo (synthetic)`**; live ActivityWatch is queried only if you select it.
- Writes launcher/server logs (never window titles) to `aw-analyzer.log` inside your user app data folder (`~/.local/share/aw-analyzer/` on Linux, `%LOCALAPPDATA%\aw-analyzer\` on Windows).

Build a standalone `onedir` bundle with PyInstaller (use a separate Python 3.12 venv if any package fails on Python 3.15):

```bash
pip install pyinstaller
pyinstaller --noconfirm aw-analyzer.spec
```

The output lands in `dist/aw-analyzer/` (gitignored). When frozen, Streamlit runs with `--global.developmentMode=false` and missing `stdout`/`stderr` (`console=False`) are redirected to `aw-analyzer.log`.

GitHub Actions (`.github/workflows/build.yml`) runs `pytest` (synthetic data only) and builds the `onedir` bundle on both `ubuntu-latest` and `windows-latest` using Python 3.12.

## Privacy Notes

- **Never leaves localhost**: Window titles are never sent to any external API, LLM, or cloud service.
- **No disk cache**: The pipeline runs strictly in memory; there is no processed-data Parquet/CSV cache.
- **Hidden in the UI**: Raw window titles are dropped in `pipeline.py` before reaching `dashboard.py`, so screenshots and demos only show app names and category totals.
- **Git hygiene**: `data/`, `*.parquet`, `*.local.csv`, and `*.local.json` are gitignored so personal exports or labels are never committed.
- **Synthetic-first development**: All tests and default demo runs use deterministic synthetic data only.

## Key Definitions & `focus_score` Formula

Configured in `config/settings.yaml`:

- **Workday boundary**: `04:00` local time (`day_boundary_hour: 4`). Events from `00:00–03:59` belong to the previous workday.
- **`after_hours`**: Local clock hour `>= 20` or `< 6` (`20:00–05:59` local time). Intervals crossing `20:00` or `06:00` are sliced to the exact second.
- **Session gap**: Consecutive active events separated by `>= 300 s` (5 minutes) start a new session.
- **`focus_score`** (per session, clamped to `0–100`):
  ```text
  streak_score     = min(longest_streak_min / 25.0, 1.0)
  low_switch_score = max(0.0, 1.0 - switch_rate_per_min / 2.0)
  focus_score      = 100.0 * (
                       0.50 * deep_work_ratio
                     + 0.25 * streak_score
                     + 0.25 * low_switch_score
                     )
  ```
  Daily `avg_focus_score` is the duration-weighted mean of that day's session scores.
- **Distraction triggers**: Contiguous `distraction` blocks lasting `>= 10 min` credit the immediately preceding non-distraction app run within the same session. Apps are ranked by `trigger_rate = trigger_count / app_uses` **only when `app_uses >= 5`**.

## Limitations

- **Synthetic results are not real accuracy**: The demo dataset and unit-test fixtures are handcrafted to test pipeline logic, not to measure real-world performance. Evaluate keyword rules and the TF-IDF + Logistic Regression held-out accuracy on your own local labelled titles before trusting live categories.
- **Triggers are patterns, not causes**: Seeing `slack` or `discord` precede a 10+ minute distraction block means they frequently happened right before it in your log — it does **not** prove the app caused the distraction (for example, you may naturally check chat right when taking a planned break).
- **Needs weeks of history**: While `min_days_for_anomaly: 7` prevents errors on small datasets, `IsolationForest`, median/MAD z-scores, and `KMeans` (`k=3`) stabilize best with **several weeks** of real activity history. Treat early flags and clusters as preliminary.

## Milestones

- [x] **M0**: Setup & hygiene (scaffold, configs, `.gitignore`, `requirements.txt`, venv)
- [x] **M1**: `collect` (`awatcher` bucket discovery, AFK subtraction, synthetic generator)
- [x] **M2**: `categorize` (keyword rules + TF-IDF / LogReg fallback, dedup before split, confidence threshold)
- [x] **M3**: `features` (5-min sessions, 04:00 workdays, `after_hours`, `focus_score`, entropy)
- [x] **M4**: `models` (`KMeans` `k=3`, `IsolationForest` + MAD reasons, distraction triggers `>= 5` uses)
- [x] **M5**: `pipeline` + Streamlit/Plotly `dashboard` (defaults to synthetic demo, no raw titles shown)
- [x] **M6**: Final documentation & full test verification
- [x] **M7**: Desktop app (`desktop.py` + `pywebview` Qt), user app data paths, Windows `.exe` rules, PyInstaller `onedir` spec, GitHub Actions Linux/Windows workflow
