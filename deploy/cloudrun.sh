#!/usr/bin/env bash
# Deploy SmartCine to Google Cloud Run, locked down to stay inside the free tier.
#
# Run it in Google Cloud Shell (https://shell.cloud.google.com):
#   git clone https://github.com/ArinSrini/SmartCine.git && cd SmartCine
#   gcloud config set project <your-project-id>
#   bash deploy/cloudrun.sh
#
# It asks for your TMDB token and the refresh secret (hidden input, nothing is written to disk),
# builds the Dockerfile with Cloud Build and deploys a public service. Re-run it to redeploy.
#
# Cost guard rails applied here:
#   - min instances 0 (nothing runs, nothing is billed, while nobody is using the app)
#   - max instances 1 (bots or traffic spikes cannot multiply the bill)
#   - request-based billing (CPU is only billed while a request is being answered)
#   - 1 vCPU / 2 GiB: the free 180,000 vCPU-s and 360,000 GiB-s both last ~50 active hours a month
#   - Artifact Registry keeps only the newest image (one ~265 MB image fits the free 0.5 GB)
#   - uploaded source archives are deleted after the build
# Also set a budget alert and a Cloud Run spend cap in Billing -> Budgets & alerts (see README).
set -euo pipefail

SERVICE="${SERVICE:-smartcine}"
REGION="${REGION:-asia-south1}"           # Mumbai (Tier 1 pricing, closest to India)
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
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  --project "${PROJECT}"

# Source deploys build with the Compute Engine default service account, which needs the builder
# role (and permission to use the project's APIs). New grants take a minute or two to propagate.
PROJECT_NUMBER="$(gcloud projects describe "${PROJECT}" --format 'value(projectNumber)')"
BUILD_SA="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
NEW_GRANT=0
for ROLE in roles/run.builder roles/serviceusage.serviceUsageConsumer; do
  if ! gcloud projects get-iam-policy "${PROJECT}" --flatten bindings[].members \
       --filter "bindings.role=${ROLE} AND bindings.members=${BUILD_SA}" --format 'value(bindings.role)' | grep -q .; then
    gcloud projects add-iam-policy-binding "${PROJECT}" --member "${BUILD_SA}" --role "${ROLE}" \
      --condition None --quiet >/dev/null
    NEW_GRANT=1
  fi
done
if [ "${NEW_GRANT}" = 1 ]; then
  echo "Granted build permissions; waiting 90 s for them to take effect..."
  sleep 90
fi

echo "Building and deploying (about 5-8 minutes the first time)..."
gcloud run deploy "${SERVICE}" \
  --project "${PROJECT}" \
  --region "${REGION}" \
  --source . \
  --allow-unauthenticated \
  --cpu 1 \
  --memory 2Gi \
  --cpu-throttling \
  --cpu-boost \
  --concurrency 8 \
  --timeout 900 \
  --min-instances 0 \
  --max-instances 1 \
  --set-env-vars "^@^TMDB_REGION=IN@TMDB_READ_TOKEN=${TMDB_READ_TOKEN}@REFRESH_TOKEN=${REFRESH_TOKEN}@SMARTCINE_AUTO_REFRESH=0@OMP_NUM_THREADS=1@OPENBLAS_NUM_THREADS=1@MALLOC_ARENA_MAX=2" \
  --quiet

echo "Keeping only the newest container image (free storage is 0.5 GB)..."
POLICY="$(mktemp)"
cat > "${POLICY}" <<'JSON'
[
  {"name": "keep-newest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 1}},
  {"name": "delete-older", "action": {"type": "Delete"}, "condition": {"tagState": "ANY"}}
]
JSON
gcloud artifacts repositories set-cleanup-policies cloud-run-source-deploy \
  --project "${PROJECT}" --location "${REGION}" --policy "${POLICY}" --quiet >/dev/null \
  || echo "  (could not set the cleanup policy; set 'keep most recent 1' on cloud-run-source-deploy in the console)"
rm -f "${POLICY}"

echo "Removing uploaded source archives..."
for b in $(gcloud storage buckets list --project "${PROJECT}" --format 'value(name)' 2>/dev/null \
           | grep -E '^(run-sources-|.*_cloudbuild$)' || true); do
  gcloud storage rm "gs://${b}/**" --quiet >/dev/null 2>&1 || true
done

URL="$(gcloud run services describe "${SERVICE}" --project "${PROJECT}" --region "${REGION}" --format 'value(status.url)')"
echo
echo "SmartCine is live at: ${URL}"
echo "Next: set the GitHub repository variable APP_URL = ${URL}"
echo "      (Settings -> Secrets and variables -> Actions -> Variables), then run the"
echo "      'Publish site to GitHub Pages' workflow so arinsrini.github.io/SmartCine shows it."
