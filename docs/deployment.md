# Zero-budget deployment

The repository contains a Docker backend, a Render blueprint, a static Cloudflare Pages build and opt-in scheduled GitHub Actions. The local workflow also runs against SQLite. Hosted mode requires PostgreSQL and refuses the SQLite fallback.

| Service | Free-plan behavior to account for |
| --- | --- |
| Cloudflare Pages | 500 builds per month, one concurrent build, 25 MiB per static asset. The frontend uses only static assets. |
| Render | 750 free instance hours per workspace per month. Free apps sleep when idle and have an ephemeral filesystem. |
| Supabase | Free projects list 500 MB of database space and can pause after one week of inactivity. |
| OpenRouter | The free router has zero token pricing and can be rate-limited or unavailable. The application reserves at most 40 attempts per UTC day globally and eight per user. |
| GitHub Actions | Standard hosted runners on public repos are free. Private repositories consume included minutes. Scheduled runs can be delayed. |

[Cloudflare Pages limits](https://developers.cloudflare.com/pages/platform/limits/) · [Render free service terms](https://render.com/docs/free) · [Supabase pricing](https://supabase.com/pricing) · [OpenRouter free routing](https://openrouter.ai/openrouter/free/) · [GitHub Actions billing](https://docs.github.com/en/actions/concepts/billing-and-usage)

## Provision

1. Create a Supabase Free project. For IPv4 clients, use the **session-mode** pooler database URL from the Connect panel. Set the DSN in the backend and GitHub secret `FINSIGHT_DATABASE_URL`. Use TLS with `sslmode=require` at minimum, or `verify-full` with the appropriate CA settings. URL-encode the password if it has reserved characters.
2. If using signed-in features, set `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` on the backend. Provision permitted accounts in Supabase Auth and disable public sign-ups in project settings for an invite-only environment. Configure matching public values on Cloudflare Pages. Grant the application `admin` role in the private `finsight.users` table to the verified account UUID after the first authenticated request.
3. Apply `render.yaml` on a **Free** web service using the Docker runtime. Set `FINSIGHT_CORS_ORIGINS` to the exact Cloudflare Pages origin. Keep payment methods disabled or spend limits at zero wherever supported. Use the generated `onrender.com` domain. `/health` checks the database schema. If Supabase is paused, resume it from its dashboard and retry the request.
4. Create a Cloudflare Pages Git project with root directory `frontend`, build command `npm ci && npm run build`, output directory `dist` and Node.js 24. Set `VITE_API_URL` to the HTTPS Render origin. If using Auth, set `VITE_SUPABASE_URL` and `VITE_SUPABASE_PUBLISHABLE_KEY`. Only `VITE_` variables are bundled into the frontend. Use the generated `pages.dev` domain.
5. Set the GitHub repository variable `FINSIGHT_REFRESH_ENABLED=true` and select demo mode. Run **Refresh stored research data** manually once to create the demo records. The job loads the versioned synthetic forecasts and simulations without training. Each rerun is idempotent. Cron runs only from the GitHub default branch after the workflow is merged.
6. To enable the assistant, use a backend-only OpenRouter key and `FREE_ONLY_MODE=true`. The router and price limits are fixed in server code. Service failures return a bounded, explicit error. The frontend can still display historical data when generation is unavailable.

[Supabase connection options](https://supabase.com/docs/guides/database/connecting-to-postgres) · [Supabase server-side user verification](https://supabase.com/docs/reference/javascript/auth-getuser) · [Cloudflare Pages build configuration](https://developers.cloudflare.com/pages/configuration/build-configuration/)

## Run research mode

Set `FINSIGHT_MODE=research` in the backend and scheduler. Use a separate database from the synthetic deployment. For private Yahoo research, confirm the provider terms, set `FINSIGHT_ALLOW_YAHOO=true`, and set `FINSIGHT_REFRESH_INSTRUMENTS` to a comma-separated catalog selection. The scheduled job installs Yahoo support only when explicitly enabled. Feed URLs configured in `FINSIGHT_RSS_URLS` must be operator-approved HTTPS feeds with redistribution permissions appropriate to the deployment.

Schedule refreshes during the interval between the last completed session and the next session's opening. The default job runs at 22:23 UTC on weekdays. The batch runner skips public inference when the daily inputs are incomplete or the prediction window is already closed. Research mode requires explicitly trained and promoted models. Model training runs locally or through the bounded manual benchmark workflow.

The schema limits daily price history queries and the operator opts into at most twelve refresh instruments. The scheduled job prunes old inference and quota records and superseded pipeline runs after 120 days by default. Set `FINSIGHT_RETENTION_DAYS` between 14 and 365 on the refresh runner to change that window. Prices, models and realized outcomes remain available for audit. Watch database usage in Supabase and export authorized backups, since free projects can pause.

No cloud resources need to be created to run the local demo. A provisioned deployment depends on the operator's service accounts and permitted data sources.
