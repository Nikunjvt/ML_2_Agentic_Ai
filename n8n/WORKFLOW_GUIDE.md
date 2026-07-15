# Current n8n workflow

## 1. Receive Customer Event

- Node: Webhook
- Method: POST
- Path: `customer-churn-agent-no-hosting`
- Purpose: receives one customer record and starts the workflow.
- In test mode, click **Execute workflow** before calling the Test URL.

## 2. Normalize Input

- Node: Edit Fields / Set
- Purpose: extracts the webhook body, applies consistent field names and data types, and supplies safe defaults.
- `allow_email_send` is Boolean and defaults to `false`.

Required customer fields:

```text
customer_id, customer_name, customer_email,
tenure_months, monthly_charges, support_calls_90d,
late_payments_12m, usage_change_pct, contract_type,
payment_method, internet_service, paperless_billing,
senior_citizen
```

## 3. Score Churn Locally

- Node: Code
- Source: `n8n/churn-scoring-code.js`
- Purpose: runs the exact exported scikit-learn preprocessing and logistic-regression equation.

It performs:

1. Numerical standardization
2. Categorical one-hot encoding
3. Logistic score calculation
4. Sigmoid probability conversion
5. Risk-tier assignment
6. Feature-contribution ranking

Output includes:

```text
churn_prediction
churn_probability
risk_tier
top_risk_factors
recommended_next_step
model_version
```

## 4. Email Send Approved?

- Node: IF
- Condition: value from `Normalize Input.allow_email_send` is true.
- False output: preview branch.
- True output: action branch.

This is an external authorization gate, not a prediction threshold.

## 5. Preview - Claude Explains

- Node: AI Agent
- Model sub-node: Claude Preview Model
- Has no Gmail tool.
- Explains the ML result, recommends an action, and may draft an email.
- Must state that it is preview mode and no email was sent.

This is the generative-AI branch.

## 6. Action - Claude Decides and Acts

- Node: AI Agent
- Model sub-node: Claude Action Model
- Tool sub-node: Send Retention Email
- Policy: call Gmail exactly once only when `risk_tier=high` and `churn_probability>=0.65`.

Email constraints:

- Under 130 words
- Never mention AI, churn score, or internal risk labels
- Never promise more than a 15% discount
- Recipient is fixed from the scored customer record

## 7. Send Retention Email

- Node: Gmail Tool
- The action agent generates the subject and body.
- The workflow supplies the customer email.
- Requires a configured Gmail OAuth credential in n8n.

The Gmail node is a tool attached to the agent, not an unconditional sequential step.

## Supporting credentials

Configure credentials only inside n8n:

```text
Claude Preview Model -> Anthropic credential
Claude Action Model  -> Anthropic credential
Send Retention Email -> Gmail OAuth credential
```

Never place credential secrets in this project folder.

