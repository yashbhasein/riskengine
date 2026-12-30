#!/usr/bin/env bash
# Saves the Google OAuth client and the list of allowed Google accounts.
set -euo pipefail
cd "${1:-$(dirname "$0")}"
read -rp "Google Client ID: " ID; ID="${ID//[[:space:]]/}"
[[ "$ID" == *.apps.googleusercontent.com ]] || { echo "It should end in .apps.googleusercontent.com. Nothing saved."; exit 1; }
read -rsp "Google Client secret (hidden): " SEC; echo; SEC="${SEC//[[:space:]]/}"
[ "${#SEC}" -ge 10 ] || { echo "That secret looks too short. Nothing saved."; exit 1; }
read -rp "Allowed Google emails, separated by commas: " EM
LIST=$(tr ", " "\n\n" <<<"$EM" | grep -v "^$" || true)
[ -n "$LIST" ] && ! grep -qvE "^[^@[:space:]*]+@[^@[:space:]]+\.[A-Za-z]+$" <<<"$LIST" || { echo "Check the email addresses. Nothing saved."; exit 1; }
(umask 077; printf "OAUTH2_PROXY_CLIENT_ID=%s\nOAUTH2_PROXY_CLIENT_SECRET=%s\nOAUTH2_PROXY_COOKIE_SECRET=%s\n" "$ID" "$SEC" "$(openssl rand -hex 16)" > google.env)
printf "%s\n" "$LIST" > emails.txt; chmod 644 emails.txt
echo "Saved. Allowed accounts: $(wc -l < emails.txt)"
