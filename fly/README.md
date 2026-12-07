# Deploying to Fly.io

An experimental CPU-only deployment of the Nano model on [Fly.io](https://fly.io/). The model weights are baked into the image, and the machine scales to zero when idle.

Change `app` in `fly.toml` to your own app name, then run this from the repository root:

```bash
fly deploy . --config fly/fly.toml
```

On a `performance-2x` machine (2 CPUs, 6 GB RAM), transcription runs at about 4x realtime and a cold start takes around 40 seconds. It handles one transcription at a time, so it's best for a single user.

## Cost

You pay for the machine while it's running, plus a small storage charge while it's stopped. In `sjc` (San Jose), a `performance-2x` machine with 6 GB costs about $93/month if it runs all the time, or about 13 cents an hour. That's $66 for the 4 GB preset plus $12 for the extra 2 GB, times a 1.19 regional markup for San Jose.

| Usage | Estimated cost per month |
| --- | --- |
| Stopped all month | about $0.50 (root filesystem storage) |
| One hour a day | about $4 |
| Eight hours a day, on weekdays | about $23 |
| Always on | about $93 |

`iad` (Ashburn) and `ewr` (Secaucus) have no regional markup, which brings the always-on price down to about $78. The machine stops a few minutes after the last request, and keeping a live transcription page open keeps it running.

These figures are from the [Fly.io pricing page](https://fly.io/docs/about/pricing/) as of December 2026.
