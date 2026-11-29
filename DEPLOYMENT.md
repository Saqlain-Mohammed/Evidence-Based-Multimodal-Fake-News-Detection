# Deploy Veritas on Linux

Use Python 3.12 and an HTTPS reverse proxy on the same host. Install CPU dependencies using the
commands in [.github/workflows/tests.yml](.github/workflows/tests.yml), inside a
virtual environment created with `python3.12 -m venv .venv`. The shipped models
are loaded from `models/public`. Optional offline transcription requires the
separate setup in [PROJECT_GUIDE.md](PROJECT_GUIDE.md).

For a hosted account-based deployment, apply the Supabase migration and configure
the Auth providers as described in the [project guide](PROJECT_GUIDE.md#hosted-accounts-and-integrations).
Set these variables in the service configuration and run from the repository root.

```bash
export SUPABASE_URL=https://your-project.supabase.co
export SUPABASE_PUBLISHABLE_KEY=your-publishable-key
export VERITAS_REQUIRE_SUPABASE=1
.venv/bin/python -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

Route HTTPS requests to the loopback service, cap request bodies at about 32 MiB for the
30 MiB file limit plus multipart overhead, and allow a response timeout for
video and audio processing. Start with one worker. Each worker loads its own
models and has its own analysis concurrency limit.

Use `GET /api/health` for readiness. Sign in and run the
[six sample cases](tests/samples/README.md). Confirm a fresh session cannot access
`/api/v2/history` without a token, and that a second signed-in user sees only their
reports. Local SQLite and provisioned API tokens remain available. Use
`VERITAS_REPORTS_FILE` to set a custom local database path.

Online evidence is opt-in and requires outbound access to `news.google.com` and
`www.factcheck.org`. URL input also needs outbound access to the article host and
any redirects. Local analysis uses the included checkpoints. If the platform
needs to defer checkpoint loading until the first request, set
`VERITAS_WARM_MODELS=0`.
