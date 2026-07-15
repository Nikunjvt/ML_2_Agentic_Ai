# From Discriminative AI to Agentic AI

This classroom project demonstrates an end-to-end customer-churn use case:

```text
Synthetic data -> scikit-learn model -> exported inference code -> n8n -> Claude -> Gmail
```

The current design runs the trained logistic-regression model directly inside an n8n Code node. It requires no FastAPI hosting, tunnel, Cloudflare, ngrok, Render, or Hugging Face deployment.

## AI stages

1. **Discriminative AI:** logistic regression predicts churn probability and risk factors.
2. **Generative AI:** Claude explains the prediction and drafts a response.
3. **Agentic AI:** after explicit approval, Claude applies a policy and can use Gmail.

## Project structure

```text
app/                            Optional local FastAPI demonstration
data/customer_churn.csv         Reproducible synthetic dataset
model/churn_pipeline.joblib     Trained scikit-learn pipeline
model/metrics.json              Test-set evaluation
model/churn_model_for_n8n.json  Exported model parameters
n8n/churn-scoring-code.js       Exact dependency-free n8n scoring code
n8n/WORKFLOW_GUIDE.md           Current node-by-node workflow configuration
sample_payloads/                Safe high- and low-risk examples
scripts/generate_dataset.py     Dataset generator
scripts/train_model.py          Training and evaluation
scripts/export_n8n_model.py     Python-to-n8n model exporter
tests/test_api.py               Optional FastAPI tests
CLASSROOM_GUIDE.md              Teaching sequence
```

## First-time setup in VS Code Command Prompt

```cmd
cd /d E:\Xavier\churn-agentic-ai-demo
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

In each later Command Prompt terminal, activate the environment with:

```cmd
.venv\Scripts\activate.bat
```

## Generate, train, and export

```cmd
python scripts\generate_dataset.py
python scripts\train_model.py
python scripts\export_n8n_model.py
python -m pytest -q
```

The exporter reads `model/churn_pipeline.joblib` and regenerates:

```text
model/churn_model_for_n8n.json
n8n/churn-scoring-code.js
```

Copy the complete contents of `n8n/churn-scoring-code.js` into the n8n Code node named **Score Churn Locally** whenever the Python model is retrained.

## Current n8n workflow

Workflow ID:

```text
evozgMwXx9dfPWnd
```

Workflow name:

```text
From Prediction to Action - Churn Agent - No Hosting
```

Flow:

```text
Receive Customer Event
  -> Normalize Input
  -> Score Churn Locally
  -> Email Send Approved?
       false -> Preview - Claude Explains
       true  -> Action - Claude Decides and Acts -> Gmail tool
```

See `n8n/WORKFLOW_GUIDE.md` for each node.

## Safe test

1. Open `sample_payloads/high_risk_preview.json`.
2. Replace `YOUR-OWN-EMAIL@example.com` with your own email.
3. Keep `allow_email_send` set to `false`.
4. Open the workflow in n8n and click **Execute workflow**.
5. Copy the Test URL displayed by the Webhook node.
6. From Command Prompt run:

```cmd
curl.exe -X POST "PASTE-TEST-WEBHOOK-URL" -H "Content-Type: application/json" --data-binary "@sample_payloads\high_risk_preview.json"
```

The false branch generates a preview and cannot use Gmail.

## Controlled action test

Only after the safe preview succeeds, change:

```json
"allow_email_send": true
```

Use only your own email address, click **Execute workflow** again, and resend the curl request. The action agent sends only when its policy also identifies the result as high risk. Immediately restore the flag to `false` afterward.

## Optional FastAPI demonstration

The `app/` folder is retained only to show students how a saved model can also be exposed as an API. It is not used by the current n8n workflow.

```cmd
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open `http://127.0.0.1:8000/docs`.

