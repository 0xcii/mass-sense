# Deploying the demo

Static site. No build step, no backend required — local inference pulls the model
straight from Robinhood Chain.

## Vercel

```bash
npm i -g vercel
cd demo
vercel --prod
```

Or import the repo at [vercel.com/new](https://vercel.com/new) and set:

- **Framework preset**: Other
- **Root Directory**: `demo`
- **Build Command**: *(empty)*
- **Output Directory**: `.`
- **Install Command**: *(empty)*

## Enabling the hosted API tier

Local inference needs nothing. To turn on the optional hosted API:

1. deploy `service/` somewhere with a public URL
2. edit `config.js`: `window.MASS_API_BASE = "https://api.yourdomain.com";`
3. redeploy

If `MASS_API_BASE` is empty the page shows the API tab as "not configured"
and everything still works locally.

## Notes

- `infer.js` is an ES module — the page must be served over http(s), not `file://`
- the on-chain chunk hashes are embedded in `index.html`; if you re-upload the
  model, regenerate them
