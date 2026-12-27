# AegisAI Cloud

The multi-tenant service: one dashboard and API. Its main use is
to keep AI systems trustworthy.

| Use | What the customer does | What AegisAI does |
| --- | --- | --- |
| AI answers | Sends its chatbot's answers with the documents the AI used | Marks unsupported statements, holds back private data, warns when the AI changes or gets worse |
| Data pipelines | Uploads a file, or sends records | Finds likely mistakes, derives rules, checks every new record, warns about drift |
| Fraud and payments | Uploads past payments with known fraud | Trains a model, scores payments, sends doubtful ones to review |
| Lending and insurance | Uploads past applications with outcomes | The same, plus a comparison between groups such as gender |
| Customer churn | Uploads past customers | The same |
| Claims | Pastes a claim or an AI answer | Checks it against Google Search, with sources |

Customers who already have a model can send its probabilities to a monitor
instead of training one here.

## Watch an AI system

Create one under AI answers, Watch your AI. Then call this for every answer,
before your user sees it:

```bash
curl https://<your address>/v1/monitors/<monitor ID>/answers \
  -H "Authorization: Bearer $AEGIS_KEY" -H "Content-Type: application/json" \
  -d '{"items": [{"id": "chat-1", "question": "When is support open?",
       "answer": "Every day.", "sources": ["Support is open Monday to Friday."]}]}'
```

| `decision` | Meaning | What to do |
| --- | --- | --- |
| `approve` | No problem found | Show the answer |
| `review` | A statement is doubtful | Show it with a warning, or ask a person |
| `reject` | Private data, a secret, or very likely wrong | Do not show it |
| `unchecked` | No sources were sent | Only private data and manipulation were checked |

The check runs on your server in about 10 milliseconds and calls no other AI.
Card, Aadhaar and PAN numbers, keys and passwords are removed before a flagged
answer is stored. Without the dashboard, use the library:

```python
from aegis.answers import check_answer

report = check_answer("Refunds take 30 days.", sources="Refunds take 7 days.")
print(report.decision, report.sentences[0].reasons)
```

A check of `/v1/answers/check` stores nothing.

## How the parts work together

1. **Model.** Three algorithms and their average compete on the customer's
   history. The best one is calibrated, and each outcome gets its own cut-off so
   that automatic decisions reach the accuracy the customer asked for. The
   report uses only cases the model never saw. The customer can choose another
   goal and see the effect first. Scored files come back riskiest first.
2. **Agent.** For a flagged case, a Gemini model looks up normal values, similar
   cases and recent activity, and tests what would change the prediction. Its
   tools only read, only within the workspace, and it never decides.
   Sensitive columns are not sent to it.
3. **Review.** A person decides. The true outcomes become training data for a
   second version, which is compared with the first before it is used.
4. **Alerts.** A webhook or email reports flagged items and drift.

Customers send their model's *probabilities*, never the model file: loading a
stranger's model file would let them run code on the server.

## Set up

1. **Database.** In the Supabase SQL editor, run the files in
   `supabase/migrations/` one after the other, in the order of their names.
2. **Sign-in.** In Supabase under Authentication, set the Site URL to the
   address of your app and add it to the redirect URLs. Under JWT Keys, use an
   asymmetric signing key. Connect your own SMTP server before you invite
   real users.
3. **Configuration.** Copy `.env.example` to `.env` and fill in the cloud
   section, and `AEGIS_ARTIFACT_KEY`. For `DATABASE_URL` use the transaction pooler address (port 6543).
4. **Check it.** `pip install -e ".[cloud]"`, then
   `python -m aegis.cloud.admin doctor`. Add `--claim` to also test Gemini,
   which runs one search.
5. **Run it.** `python -m aegis.cloud`, or
   `docker compose -f docker-compose.cloud.yml up --build`.

## Sell plans

1. In Razorpay, create a monthly plan for each paid plan, and a webhook to
   `https://<your address>/webhooks/razorpay` with all `subscription.*` events.
2. Put the key ID, key secret and webhook secret in `.env`.
3. `python -m aegis.cloud.admin connect-plan pro plan_XXXXXXXXXXXXXX`

The price is copied from Razorpay, so the price shown is the price charged. A
plan stays hidden until it is connected. Quotas and limits are rows in
`aegis.plans`; the values in the migration are starting points to adjust.

Use Razorpay test mode for a complete subscribe, renew and cancel cycle before
you switch to live keys.

## How well it works

`benchmarks/README.md` lists results on public data and how to repeat them.
`python -m aegis.cloud.admin test-claims` checks 14 claims with known answers.
It needs only `GEMINI_API_KEY` and runs 14 paid searches.

## Send data

```bash
curl https://<your address>/v1/monitors/<monitor ID>/records \
  -H "Authorization: Bearer $AEGIS_KEY" -H "Content-Type: application/json" \
  -d '{"items": [{"id": "order-1", "data": {"amount": 120}}]}'
```

Interactive reference: `/docs`. Repeating a request counts and charges it
again, so retry only after a connection error or a 503.

## Scale

The service keeps no state of its own, so run as many instances as needed
behind a load balancer. Quotas and rate limits are enforced in Postgres and
stay exact across instances. Drift histograms grow with the number of fields,
not with traffic. Only flagged items are stored one by one.

Training runs in a process of its own. For heavier use, start separate workers
with `python -m aegis.cloud.worker` and set `AEGIS_EMBEDDED_WORKER=false`; the
cloud compose file does this.

Keep `DB_POOL_SIZE` × instances below the connection limit of your database
plan. Checks, reviews and history are purged after 90 days by
a nightly job, so train again before reviews expire. Training data stays until
the model is deleted.

## Decisions about people

Loans, insurance and similar decisions are regulated. AegisAI supports the
decision; it is not legal approval to automate it.

- Leaving out a sensitive column does not make a model fair, because other
  columns can stand in for it. Read the group comparison and explain large gaps.
- Reviews cover only flagged cases, so a model trained mostly on them sees an
  unusual sample. Add normal cases with known outcomes too.
- Customers must be allowed to process the personal data they upload. Asking
  the agent sends the case, without its sensitive columns, to Google.

## Alerts for your own system

Webhooks carry `X-Aegis-Timestamp` and `X-Aegis-Signature`. The signature is the
hex HMAC-SHA256 of `<timestamp>.<raw body>` with the secret shown when the
webhook was added.

## Google's terms

Claim checks use Grounding with Google Search. Google's
[terms](https://ai.google.dev/gemini-api/terms) require a paid project, allow
showing results only to the person who asked, and forbid reselling, caching or
automated collection. The defaults follow this: claim history is private to
its author, search suggestions are shown but not stored, and API keys cannot
check claims. Read the terms, or ask a lawyer, before you charge for this
feature or set `AEGIS_CLAIMS_VIA_API_KEY=true`.

## Not included yet

Team invitations, invoices with GST, and account
deletion from the dashboard.
