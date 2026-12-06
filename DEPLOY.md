# Deploy Job Assistant Platform to Render (free)

You get two public HTTPS links — no local servers, no credit card:

- **App (share this):** `https://job-assistant-ui.onrender.com`
- **API:** `https://job-assistant-api.onrender.com`

---

## What you need (5 minutes of setup)

| Thing | Where |
|---|---|
| GitHub account | https://github.com (you have one) |
| Render account | https://render.com → **Sign up with GitHub** |
| Gemini API key | https://aistudio.google.com/apikey → Create API key |

---

## Step 1 — Upload the code to GitHub

1. On GitHub click **+ → New repository**
   - Name: `job-assistant-platform`
   - Visibility: **Private** or **Public** (either works)
   - Click **Create repository**
2. On the empty repo page click **"uploading an existing file"**
3. Drag the **contents** of your project folder into the browser
   (select everything *inside* `job-assistant-platform (3)` — `app`, `frontend`,
   `scripts`, `samples`, `render.yaml`, `Dockerfile`, `docker-compose.yml`,
   `README.md`, `requirements.txt`, `.env.example` — so `render.yaml` sits at the
   repo's top level)
4. ⛔ **Leave out two things:**
   - **`.env`** — contains your Gemini API key; never put it in a repo
   - **`data/`** — local database and uploaded files
5. Click **Commit changes**

## Step 2 — Create the Render Blueprint

1. Go to https://dashboard.render.com → **New +** → **Blueprint**
2. Connect GitHub (Render asks permission once — accept, pick your repo)
3. Render finds `render.yaml` and shows **two services**
   (`job-assistant-api` and `job-assistant-ui`) → click **Apply**
4. When prompted for **GEMINI_API_KEY**, paste your key → **Deploy**

> If no prompt appeared: after deploy, open **job-assistant-api → Environment**
> and add `GEMINI_API_KEY` there, then **Manual Deploy → Clear build cache & deploy**.

## Step 3 — Wait, then open your app

- Builds take ~3–6 minutes (both services must say **Live**)
- Open **https://job-assistant-ui.onrender.com** 🎉

---

## Good to know (Render free tier)

- **First visit after ~15 min idle takes ~1 minute** — Render shows a loading
  page while the service wakes up. Normal for the free plan.
- **Data resets when the service sleeps or redeploys.** Files and the local
  SQLite database live on Render's temporary disk. Do a demo in one sitting;
  for permanent data add a free [Neon](https://neon.com) Postgres and set
  `DATABASE_URL` in the api service.
- **750 free instance hours per month** (shared by both services) — sleeping
  services use no hours, plenty for demos.
- Your **Gemini key stays secret** — it lives only in Render's environment
  settings, never in the repo.

## Updating the app later

Change files in GitHub (web editor or `git push`) → Render **redeploys
automatically** on the default branch.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `llm_key=MISSING` in logs | Add `GEMINI_API_KEY` on the api service → Environment → redeploy |
| Service name already taken | Rename the service in Render, and set the other service's `NICEGUI_API_URL` to the new `https://<new-name>.onrender.com` |
| First page load fails | Wait for the wake (up to ~60 s) and refresh |
| Build fails | Check the build log; the repo must contain `requirements.txt`, `Dockerfile`, `app/`, `frontend/` at the top level |
| Old local app still running | Irrelevant — Render runs its own copies; you can stop the local terminals |
