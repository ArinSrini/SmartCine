#!/usr/bin/env bash
# Deploy SmartCine to Google Cloud Run in one command.
#
# Run it in Google Cloud Shell (https://shell.cloud.google.com), from the repository folder:
#   git clone https://github.com/ArinSrini/SmartCine.git && cd SmartCine && bash deploy/cloudrun.sh
#
# It asks for your TMDB token and the refresh secret (input is hidden, nothing is written to disk),
# builds the Dockerfile with Cloud Build, and deploys a public service capped at one instance so it
# stays within Cloud Run's free tier for a hobby project. Re-run it any time to redeploy.
set -euo pipefail

SERVICE="${SERVICE:-smartcine}"
REGION="${REGION:-asia-south1}"           # Mumbai; any Cloud Run region works
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"

if [ -z "${PROJECT}" ]; then
  echo "No Google Cloud project selected. Run: gcloud config set project <your-project-id>" >&2
  exit 1
fi
echo "Project: ${PROJECT}   Region: ${REGION}   Service: ${SERVICE}"

if [ -z "${TMDB_READ_TOKEN:-}" ]; then
  read -r -s -p "TMDB API Read Access Token (input hidden): " TMDB_READ_TOKEN; echo
fi
if [ -z "${REFRESH_TOKEN:-}" ]; then
  read -r -s -p "REFRESH_TOKEN (the same value as the GitHub secret; input hidden): " REFRESH_TOKEN; echo
fi

echo "Enabling the required APIs (first run only)..."
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project "${PROJECT}"

echo "Building and deploying (about 5-8 minutes the first time)..."
gcloud run deploy "${SERVICE}" \
  --project "${PROJECT}" \
  --region "${REGION}" \
  --source . \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1 \
  --concurrency 8 \
  --timeout 900 \
  --min-instances 0 \
  --max-instances 1 \
  --set-env-vars "TMDB_REGION=IN,TMDB_READ_TOKEN=${TMDB_READ_TOKEN},REFRESH_TOKEN=${REFRESH_TOKEN}" \
  --quiet

URL="$(gcloud run services describe "${SERVICE}" --project "${PROJECT}" --region "${REGION}" --format 'value(status.url)')"
echo
echo "SmartCine is live at: ${URL}"
echo "Next: on GitHub, set the repository variable APP_URL = ${URL}"
echo "      (Settings -> Secrets and variables -> Actions -> Variables), then run the"
echo "      'Publish site to GitHub Pages' workflow so arinsrini.github.io/SmartCine shows it."
