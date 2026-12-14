# Deploy ClaimVen on Linux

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

## Deploy on Vercel

Deploy from a clean checkout with the Vercel CLI. To include the noncommercial V6 image
detector, run `python scripts/stage_image.py` first. The script verifies the local
Detectra weights and stages them under models/public. Do not commit the weights.
The source is [Detectra](https://huggingface.co/s-gehring/detectra-openfake)
under CC BY-NC 4.0. The Vercel runtime uses the smaller packaged video and audio
models. GPTTrace, W2V2-AASIST, offline Whisper and Ollama require a separate host.
Keep BRAVE_SEARCH_API_KEY and FACT_CHECK_TOOLS_KEY in sensitive production variables.
Verify /api/config and /api/v2/models after deploying. Vercel gives FastAPI the
website and API routes, while the Linux dependency lock selects the CPU-only
Torch wheel and excludes training-only packages. If the account prompts you
to enable Large Functions, enable it before retrying the deployment.

```sh
vercel deploy --prod
```

Without Supabase credentials the Vercel deployment runs analyses in guest mode.
Guest reports stay in the current page. Set `SUPABASE_URL`,
`SUPABASE_PUBLISHABLE_KEY`, and `VERITAS_REQUIRE_SUPABASE=1` on the Vercel project
to enable account-backed history. Apply the migration and allow the deployed URL
and `/?recover=1` in Supabase Auth. Configure `DROPBOX_APP_KEY` and allow the
deployment domain if Dropbox import is required.

Authenticated browser uploads go directly to the private Supabase bucket
`claimven-inputs` (20,000,000 bytes per file). Apply both migrations before
deploying. The analysis API reads each object with the caller's JWT. The
browser removes it after analysis, including on errors. A failed or interrupted
cleanup can leave a private object. Signing in again retries removal of the oldest abandoned uploads after 24 hours. Direct multipart requests on Vercel have
a 4 MB application limit. News URL and Dropbox imports support up to 30 MiB.
Set `FACT_CHECK_TOOLS_KEY` to include Google-indexed publisher ratings in retrieval.
Vercel starts models on demand to keep the homepage and health endpoint
fast. The first analysis of a modality can take longer.

### Connect a custom domain

1. Open the existing Vercel project's **Settings → Domains** and add the domain
   you purchased to the Production environment. To serve both the apex and the
   `www` hostname, add both and choose one as the primary URL. Set the other
   hostname to redirect to it in Vercel.
2. Open the DNS settings with the provider that manages the domain's
   nameservers. Copy the exact records Vercel shows. The apex normally uses
   an `A` record with host `@`. The `www` hostname normally uses a `CNAME` record.
   If ownership verification requests a `TXT` record, add it as shown. Keep
   unrelated records, including email `MX` and email verification records.
3. Wait for Vercel to show **Valid Configuration** and provision HTTPS. Verify
   the homepage, the redirect if configured, and `/api/health` from the new URL.
4. If Supabase Auth is configured, add the primary HTTPS origin as its site
   URL and allow the homepage and `/?recover=1` callback URLs. If Dropbox import
   is configured, add the custom hostname to the Dropbox Chooser allowlist.

When Vercel Git integration is enabled, new commits on the configured production branch can trigger a deployment. With Git integration disconnected, deploy manually when the project is ready to resume. A custom domain can point to the existing production deployment.
See [Vercel's domain setup guide](https://vercel.com/docs/domains/set-up-custom-domain).
