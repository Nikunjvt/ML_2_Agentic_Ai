# 60-minute classroom guide

## Learning objective

Students already understand machine learning. The goal is to show how a prediction becomes a governed external action.

```text
Discriminative AI predicts.
Generative AI explains and creates.
Agentic AI reasons with tools and acts within permission boundaries.
```

## 0-7 minutes: Start with the business problem

Ask: "If a model predicts that a customer will leave, what happens next?"

Explain that a prediction in a notebook does not retain a customer. A business process must interpret the prediction and decide whether an action is appropriate.

## 7-20 minutes: Build the discriminative model

Open:

```text
scripts/generate_dataset.py
scripts/train_model.py
```

Show:

- synthetic features and the `churn` label;
- train/test split;
- StandardScaler for numeric values;
- OneHotEncoder for categorical values;
- LogisticRegression;
- probability, accuracy and ROC-AUC.

Run:

```cmd
python scripts\generate_dataset.py
python scripts\train_model.py
```

Key statement: "This model predicts what is likely to happen, but it does not perform a business action."

## 20-30 minutes: Bridge Python and n8n

Open:

```text
scripts/export_n8n_model.py
model/churn_model_for_n8n.json
n8n/churn-scoring-code.js
```

Explain that the exporter reads the trained scikit-learn pipeline and extracts:

- numeric means and scales;
- one-hot categories;
- feature names;
- logistic coefficients;
- intercept.

The JavaScript applies the same model equation:

```text
z = intercept + sum(feature_value * coefficient)
probability = 1 / (1 + exp(-z))
```

Run:

```cmd
python scripts\export_n8n_model.py
```

Key statement: "We export inference, not training. n8n is executing the already learned model."

## 30-40 minutes: Explain n8n node by node

Open workflow `evozgMwXx9dfPWnd` and move left to right:

1. Webhook receives customer JSON.
2. Normalize Input cleans names and types.
3. Score Churn Locally runs the exported model.
4. Email Send Approved? enforces explicit authorization.
5. False branch gives Claude no Gmail tool.
6. True branch gives the action agent a narrowly scoped Gmail tool.

Point out that the model and Gmail tool are attached sub-nodes. They provide capabilities to the AI agents.

## 40-49 minutes: Generative preview

Keep:

```json
"allow_email_send": false
```

Execute the workflow and send the high-risk payload. Inspect every node's output.

Ask: "Did the AI act?"

Answer: "No. It explained and drafted content, but the Gmail tool was structurally unavailable."

## 49-56 minutes: Agentic action

Use only your own email address and change:

```json
"allow_email_send": true
```

Execute again. The action agent now:

1. observes the ML result;
2. evaluates the high-risk policy;
3. prepares a customer-safe message;
4. selects the Gmail tool;
5. performs the external action;
6. reports what it did.

Show the received email, then immediately return the flag to `false`.

## 56-60 minutes: Governance discussion

Discuss:

- false positives and model error;
- explicit approval gates;
- limited tool permissions;
- privacy and customer consent;
- audit logs;
- rate limits and retries;
- measuring whether the action actually improves retention.

Close with:

> Machine learning predicts the future. Generative AI communicates what the prediction means. Agentic AI closes the loop by taking an authorized action in the real world.

