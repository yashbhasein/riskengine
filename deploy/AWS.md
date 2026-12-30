# Hosting riskengine on AWS

One small EC2 server runs two things:

| Part | When | What it does |
|---|---|---|
| `nightly` | 16:15 IST, Monday to Friday | Downloads today's candles, updates the forecasts, rebuilds the risk snapshot and the Risk tab |
| `api` | Always | Serves the Risk tab and the JSON API. It can only read the results |

The API has no login, so it is reachable only from the server itself until you turn on the password-protected public address in step 7.

## Before you start

- **The holdings file**, `positions.csv`: `symbol,quantity[,sector,member,strategy]`
- **An Upstox Analytics Token.** It is read-only and lasts a year, unlike the normal token, which expires every night at 3:30 AM. Create it on the Upstox Developer Apps page, Analytics tab. Use the club's account rather than a member's if there is one.
- **The existing candle folder**, if someone has it (one CSV per stock). Without it the server downloads history itself, but only for the stocks you hold, and the main model works better with more stocks to learn from.

## 1. Create the server

EC2 console, region **Mumbai (ap-south-1)**, Launch instance:

| Setting | Choose |
|---|---|
| Image | Ubuntu Server 24.04 LTS, **64-bit (Arm)** |
| Type | `t4g.small` (2 GB) for a club-sized list of stocks, `t4g.medium` (4 GB) for the NIFTY 500 |
| Key pair | Create one and keep the `.pem` file safe |
| Network | Allow SSH from **My IP** only. Do not open 8766, ever |
| Storage | 30 GB gp3, encrypted |

Then, under Elastic IPs, allocate one and attach it to the server, so its address does not change. In Billing, create a budget with an email alert.

## 2. Install Docker

```bash
ssh -i your-key.pem ubuntu@SERVER_IP
sudo apt update && sudo apt install -y docker.io docker-compose-v2 docker-buildx git
sudo usermod -aG docker ubuntu && exit          # log in again for this to take effect
```

## 3. Get the code and settings

```bash
git clone https://github.com/yashbhasein/riskengine.git
cd riskengine/deploy
cp env.example .env && chmod 600 .env
nano .env                                       # paste UPSTOX_ACCESS_TOKEN
mkdir -p data/live data/run data/risk
```

Create `data` yourself, as above, before starting anything: otherwise Docker creates it owned by root and the job cannot write to it.

## 4. Copy the data up

From your own computer:

```bash
scp -i your-key.pem positions.csv ubuntu@SERVER_IP:riskengine/deploy/data/
scp -i your-key.pem -r path/to/candles/. ubuntu@SERVER_IP:riskengine/deploy/data/live/      # if you have them
```

The holdings and candles stay in `deploy/data`, which git ignores. Never commit them: the repository is public.

## 5. First run

```bash
docker compose build
docker compose run --rm nightly
```

The first run is the slow one. A stock with no candle file needs about 65 requests (January 2022 to now) at 3 per second, so roughly 20 seconds each: 60 stocks take about 20 minutes, 500 take about 3 hours. Run it inside `tmux` so a dropped connection does not stop it. Later runs fetch only new candles.

It should end with `[nightly] done`. Read any `WARNING` lines above that.

## 6. Start it, look at it, and schedule it

```bash
docker compose up -d
sudo cp riskengine-nightly.service riskengine-nightly.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now riskengine-nightly.timer
systemctl list-timers riskengine-nightly.timer      # shows the next run
```

To open the Risk tab from your own computer, without making anything public:

```bash
ssh -i your-key.pem -L 8766:localhost:8766 ubuntu@SERVER_IP
```

Keep that open and visit http://localhost:8766.

**If only one or two people need it, stop here.** This is the safest setup.

## 7. Public address with a password (when the club or the WSC site needs it)

1. Point a domain or subdomain (an A record) at the Elastic IP.
2. In the server's security group, open ports **80 and 443** to everyone.
3. Make a password hash: `docker run --rm -it caddy:2-alpine caddy hash-password`
4. In `.env`, set `DOMAIN`, `WEB_USER` and `WEB_PASSWORD_HASH`. Keep the single quotes around the hash.
5. `docker compose --profile public up -d`

The https certificate is created and renewed automatically. Check that `https://DOMAIN` asks for the password.

If the WSC site uses the API, call it from WSC's **server**, never from browser code: anything in the page would reveal the password to every visitor.

### Other ways to go public

`deploy/weblogin` has two alternatives to the shared password. Use only one of the three at a time, since each needs ports 80 and 443. Do steps 1 and 2 above, start the API (`docker compose up -d` in `deploy`), then:

```bash
cd ~/riskengine/deploy/weblogin
echo "DOMAIN=risk.example.org" > .env
```

- **Google login** (`google.yaml`): only the Google accounts you list get in. In Google Cloud, create an OAuth client of type Web application with the redirect address `https://DOMAIN/oauth2/callback`, then run `./set-google-login.sh` and `docker compose -f google.yaml up -d`.
- **No login** (`public.yaml`): `docker compose -f public.yaml up -d`. Anyone can then see the holdings, their quantities and the risk numbers, so use it only if everyone whose holdings they are agrees.

To take the site offline, run the same command with `down` in place of `up -d`.

## Automatic updates

A push to `main` runs the tests on GitHub (Actions tab). If they pass, GitHub signals the server, which fetches `main`, builds it, tries it beside the running version, switches over and recalculates from the prices it already has. If a step fails, the old version stays. The page header shows the version that made the page: the first 7 characters of the commit.

So to deploy, just push to `main`. The holdings, `.env`, `deploy/weblogin` and the systemd files are not updated this way.

**Anyone who can push to `main` can run code on the server that holds the broker token.** Keep that list short; requiring a reviewed pull request (GitHub, Settings, Branches) is a good safeguard.

To set it up, with the site running from `deploy/weblogin` and the address in `.github/workflows/deploy.yml` set to yours:

```bash
mkdir -p ~/riskengine-update/signal
cd ~/riskengine/deploy/update && docker compose up -d
sudo cp riskengine-update.* /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl enable --now riskengine-update.path riskengine-update.timer
```

| To | Run |
|---|---|
| See what the last updates did | `journalctl -u riskengine-update -n 40` |
| Look for an update now | `sudo systemctl start riskengine-update` |
| Retry a version that failed | `FORCE=1 ~/riskengine/deploy/update/update.sh` |
| Turn automatic updates off | `sudo systemctl disable --now riskengine-update.path riskengine-update.timer` |

## Day to day

| To | Run, in `riskengine/deploy` |
|---|---|
| See last night's run | `journalctl -u riskengine-nightly -n 60` |
| Run it now | `docker compose run --rm nightly` |
| Change the holdings | Replace `data/positions.csv`, then run it now |
| Install an update by hand | `git pull && docker compose build && docker compose up -d` (add `--profile public` after `compose` in the last command if you use step 7) |
| Stop everything | `docker compose --profile public down` |

If a night fails, the site keeps showing the last good numbers, and the page warns when they were made for a past session. Nobody is notified, so check the page or the log now and then.

**Back up** by turning on daily EBS snapshots (EC2 console, Lifecycle Manager). Candles can be downloaded again; the holdings cannot.

**Renew the Upstox token** once a year.
