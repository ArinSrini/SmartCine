#!/usr/bin/env bash
# Print what Cloud Run knows about the SmartCine service: readiness, the serving revision, the
# container images in the registry, cleanup policies and the most recent warnings/errors.
# Usage (Cloud Shell, in the repo folder):  bash deploy/diagnose.sh
set -uo pipefail

SERVICE="${SERVICE:-smartcine}"
REGION="${REGION:-asia-south1}"
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REPO="${REGION}-docker.pkg.dev/${PROJECT}/cloud-run-source-deploy"

echo "== Service conditions"
gcloud run services describe "${SERVICE}" --project "${PROJECT}" --region "${REGION}" \
  --format 'table(status.conditions[].type,status.conditions[].status,status.conditions[].message)'

REV="$(gcloud run services describe "${SERVICE}" --project "${PROJECT}" --region "${REGION}" \
  --format 'value(status.latestReadyRevisionName)')"
echo; echo "== Serving revision: ${REV}"
gcloud run revisions describe "${REV}" --project "${PROJECT}" --region "${REGION}" \
  --format 'value(status.imageDigest)'
gcloud run revisions describe "${REV}" --project "${PROJECT}" --region "${REGION}" \
  --format 'table(status.conditions[].type,status.conditions[].status,status.conditions[].message)'

echo; echo "== Images in ${REPO}"
gcloud artifacts docker images list "${REPO}" --include-tags --project "${PROJECT}" \
  --format 'table(package.basename(),version,tags,createTime)' 2>&1

echo; echo "== Cleanup policies"
gcloud artifacts repositories list-cleanup-policies cloud-run-source-deploy \
  --project "${PROJECT}" --location "${REGION}" 2>&1

echo; echo "== Recent warnings and errors (last 12 h)"
gcloud logging read \
  "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${SERVICE}\" AND severity>=WARNING" \
  --project "${PROJECT}" --freshness 12h --limit 25 \
  --format 'value(timestamp,severity,textPayload,jsonPayload.message,protoPayload.status.message)' 2>&1
