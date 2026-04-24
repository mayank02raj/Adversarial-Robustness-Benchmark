# Adversarial Robustness Benchmark (ARB)

[![CI](https://github.com/yourusername/adversarial-robustness-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/adversarial-robustness-benchmark/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![codecov](https://codecov.io/gh/yourusername/adversarial-robustness-benchmark/branch/main/graph/badge.svg)](https://codecov.io/gh/yourusername/adversarial-robustness-benchmark)

A model-agnostic adversarial robustness benchmarking platform with **false champion detection**, defense evaluation, and drift monitoring. Upload a trained PyTorch or scikit-learn model with test data and receive a full adversarial audit.

## Architecture

```
                          +------------------+
                          |  Streamlit UI    |
                          |  (dashboard.py)  |
                          +--------+---------+
                                   |
                          +--------v---------+
                          |  FastAPI Server   |
                          |  (server/app.py)  |
                          +--------+---------+
                                   |
              +--------------------+--------------------+
              |                    |                    |
    +---------v--------+  +-------v--------+  +--------v--------+
    |  Attack Engine   |  | Defense Engine |  |   Evaluator     |
    |  (attacks.py)    |  | (defenses.py)  |  | (evaluator.py)  |
    |                  |  |                |  |                 |
    | FGSM, PGD, C&W,  |  | Adv. Training, |  | False Champion, |
    | DeepFool,Boundary|  | Preprocessing, |  | Leaderboard,   |
    +------------------+  | Ensemble,      |  | Drift Monitor  |
                          | Feat. Squeezing|  +---------+-------+
                          +----------------+            |
                                                +-------v-------+
                                                | Report Gen    |
                                                | (report.py)   |
                                                | JSON + Text   |
                                                +---------------+
```

## Key Features

- **5 Attack Suite**: FGSM, PGD, C&W, DeepFool, Boundary Attack
- **4 Defense Evaluators**: Adversarial training, input preprocessing, ensemble, feature squeezing
- **False Champion Detection**: Per-class robustness analysis exposing deceptive aggregate metrics
- **Drift Monitoring**: KS-test based robustness degradation detection over time
- **Model-Agnostic**: Unified `ModelAdapter` for PyTorch and scikit-learn
- **Persistent Leaderboard**: JSON-backed model comparison rankings
- **Report Generation**: JSON and human-readable text formats
- **Production Security**: API key auth, rate limiting, CORS lockdown, upload validation

## Quickstart

```bash
docker compose up --build
# API:       http://localhost:8000
# Dashboard: http://localhost:8501
```

### Local Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn arb.server.app:app --reload --port 8000
streamlit run src/arb/dashboard.py
pytest tests/ -v --cov=arb
```

### Python API

```python
from arb.attacks.attacks import ModelAdapter, AttackEngine
from arb.evaluation.evaluator import Evaluator
from arb.models import AttackConfig, AttackType, AuditConfig
from arb.utils.report import ReportGenerator

adapter = ModelAdapter(your_model, device="cuda")
config = AuditConfig(
    model_name="MyModel",
    attacks=[
        AttackConfig(attack_type=AttackType.FGSM, epsilon=0.03),
        AttackConfig(attack_type=AttackType.PGD, epsilon=0.03, steps=20),
    ],
)

evaluator = Evaluator()
report = evaluator.run_audit(adapter, x_test, y_test, config)

print(ReportGenerator.to_text(report))
ReportGenerator.save(report, "audit_report.json")
```

## API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | `/api/v1/health` | No | Health check |
| POST | `/api/v1/audit` | Yes | Submit model + data for audit |
| GET | `/api/v1/audit/{id}` | No | Retrieve audit results |
| GET | `/api/v1/leaderboard` | No | Model leaderboard |
| POST | `/api/v1/leaderboard` | Yes | Submit to leaderboard |

## False Champion Detection

A *false champion* is a class where clean accuracy exceeds 85% but robust accuracy drops below 40% under attack, with a gap exceeding 45 percentage points. This directly addresses the problem of NIDS models appearing strong in aggregate metrics while being critically vulnerable on specific attack categories.

## License

MIT
