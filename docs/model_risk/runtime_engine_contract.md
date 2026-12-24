# Runtime AML Risk Engine Contract

## Local Runtime

The Streamlit application automatically loads the fitted artifacts from `models/` when `AML_API_URL` is not configured. This allows the complete interactive application to run with one Streamlit process.

## FastAPI Runtime

The same engine is exposed through:

- `GET /health`
- `GET /models`
- `POST /predict/transaction`
- `POST /predict/anomaly`
- `POST /predict/account`
- `POST /explain/transaction`
- `POST /explain/anomaly`
- `POST /explain/account`

Set `AML_API_URL` in the Streamlit environment to route scoring through the API instead of the embedded local runtime.
