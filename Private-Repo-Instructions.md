# Private GitHub Repository & Cloudflare Pages Cutover Instructions

## Why You Must Cut Over Hosting Before Flipping Repo Visibility

Right now, `https://thedigitalfuturist.com` is hosted directly on **GitHub Pages** under a **GitHub Free** account. Flipping `thomascherickal/thomascherickal.github.io` to `private` before Cloudflare Pages is serving traffic will immediately unpublish GitHub Pages and return `404` on `thedigitalfuturist.com` and `www.thedigitalfuturist.com`.

### Verified Current Infrastructure State

| Component | Current Live State | Impact If Flipped to Private Immediately |
| :--- | :--- | :--- |
| **`thedigitalfuturist.com` DNS & Hosting** | Authoritative nameservers are `ns1.wordpress.com`, `ns2.wordpress.com`, and `ns3.wordpress.com`. Apex `A` records point to GitHub Pages (`185.199.108.153`, `185.199.109.153`, `185.199.110.153`, `185.199.111.153`) and `www` `CNAME` points to `thomascherickal.github.io`. | GitHub Free only serves GitHub Pages from public repositories. Making the repository private immediately disables GitHub Pages and takes `thedigitalfuturist.com` offline unless DNS already points to Cloudflare Pages. |
| **Cloudflare Pages Project** | Your `portfolio-hub` repository (`portfolio.thedigitalfuturist.com` -> `portfolio-hub-4es.pages.dev`) is already connected to the `Cloudflare Workers and Pages` GitHub App, **but `thomascherickal.github.io` is not yet connected to a Cloudflare Pages project**. | No Cloudflare Pages deployment exists yet for `thedigitalfuturist.com`. |
| **Cloudflare GitHub App Permissions** | `Cloudflare Workers and Pages` is installed on your GitHub account. | If the app is configured for *Only select repositories*, `thomascherickal/thomascherickal.github.io` must be added to its allowed repository list so Cloudflare continues pulling commits after the repository becomes private. |
| **GitHub Actions (`.github/workflows/indexnow.yml`)** | Runs on `push` to `main` using unlimited public-repo minutes. | Continues working on private repositories using your 2,000 free private-repo GitHub Actions minutes per month (~1 minute per push). |
| **Repository Links Across the Site** | Zero public HTML pages link to `github.com/thomascherickal/thomascherickal.github.io` (the site footer links to your profile `https://github.com/thomascherickal`, which remains public). Only line 6 of `README.md` has a `Deployment: GitHub Pages` badge pointing to the repository URL. | Zero broken visitor links on `thedigitalfuturist.com`. Update the `README.md` badge from `GitHub Pages` to `Cloudflare Pages` after cutover. |

---

## Zero-Downtime Cutover Checklist

Follow these steps in exact order so `https://thedigitalfuturist.com` never goes offline:

### Step 1 - Grant the Cloudflare GitHub App Access to This Repository
1. Open GitHub -> **Settings** -> **Applications** -> **Installed GitHub Apps** -> **Cloudflare Workers and Pages** -> **Configure**.
2. Under **Repository access**, either keep **All repositories** enabled or explicitly add `thomascherickal/thomascherickal.github.io` to **Only select repositories** and click **Save**.

### Step 2 - Create the Cloudflare Pages Project
1. Log in to the **Cloudflare Dashboard** -> **Compute (Workers & Pages)** -> **Create** -> **Pages** -> **Connect to Git**.
2. Select the GitHub repository `thomascherickal/thomascherickal.github.io`.
3. Configure the build settings for static pre-rendered HTML:
   - **Project name**: e.g. `thedigitalfuturist` (creates `thedigitalfuturist.pages.dev`, or similar)
   - **Production branch**: `main`
   - **Framework preset**: `None`
   - **Build command**: *(leave empty)*
   - **Build output directory**: `/` (or `.`)
4. Click **Save and Deploy** and verify the site loads cleanly on the generated `*.pages.dev` preview URL.

### Step 3 - Attach Custom Domains in Cloudflare Pages
1. Inside your new Cloudflare Pages project, open **Custom domains** -> **Set up a custom domain**.
2. Add `thedigitalfuturist.com` and `www.thedigitalfuturist.com`.
3. Note the DNS instructions shown by Cloudflare:
   - **Option 1 (Recommended - Full Cloudflare DNS)**: Move `thedigitalfuturist.com` nameservers from `ns1-3.wordpress.com` to the two Cloudflare nameservers assigned to your zone (ensure existing records like `portfolio` -> `portfolio-hub-4es.pages.dev` and any email `MX` / `TXT` records are preserved in Cloudflare DNS). Cloudflare will automatically bind apex `thedigitalfuturist.com` and `www.thedigitalfuturist.com` to your Pages project with automatic SSL.
   - **Option 2 (Keep WordPress.com DNS)**: Point `www` `CNAME` (and apex `ALIAS`/`ANAME` or Cloudflare zone apex records, as supported) to `<your-pages-project>.pages.dev` and complete domain verification in Cloudflare Pages.

### Step 4 - Verify Live Cutover Before Privatizing
Confirm that `https://thedigitalfuturist.com` is resolving through Cloudflare IP addresses (e.g. `172.66.x.x` / `104.21.x.x`) rather than GitHub Pages (`185.199.108-111.153`):

```bash
dig +short thedigitalfuturist.com
curl -sI https://thedigitalfuturist.com | grep -iE "server:|cf-ray:"
```

Once `server: cloudflare` and a `cf-ray` header appear, live traffic is 100% served by Cloudflare Pages.

### Step 5 - Make the GitHub Repository Private
Once Step 4 is confirmed, run:

```bash
gh repo edit thomascherickal/thomascherickal.github.io \
  --visibility private \
  --accept-visibility-change-consequences
```

After making the repository private:
1. Trigger a small test commit/push to `main` and confirm in **Cloudflare Dashboard -> Workers & Pages** that the Cloudflare GitHub App builds and deploys the private commit automatically.
2. Optionally remove the legacy `CNAME` file (only used by GitHub Pages) and update the deployment badge on line 6 of `README.md` to `Cloudflare Pages`.
