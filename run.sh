#!/usr/bin/env bash
# One script to run the RAG chatbot.
#
#   ./run.sh deploy    build image, push to GCP, deploy on Cloud Run, print the public link
#   ./run.sh local     run the app on this Mac in Docker (http://localhost:8080)
#   ./run.sh destroy   delete everything on GCP (stops using credits)
#
# Your OpenAI key is asked for at run time (or read from $OPENAI_API_KEY).
# It is stored only in Google Secret Manager - never in any file in this repo.
set -euo pipefail

cd "$(dirname "$0")"          # always run from the repo folder
REGION="us-central1"
PREFIX="rag-bot"
SECRET="${PREFIX}-openai-key"
TAG="$(date +%Y%m%d-%H%M%S)"  # new tag each deploy, so Cloud Run always runs the latest code

say()  { printf "\n\033[1;34m==> %s\033[0m\n" "$1"; }
fail() { printf "\n\033[1;31mERROR: %s\033[0m\n" "$1"; exit 1; }

need_tools() {
  for t in "$@"; do
    if ! command -v "$t" >/dev/null 2>&1; then
      case "$t" in
        gcloud) fail "gcloud is not installed. Run: brew install --cask google-cloud-sdk" ;;
        docker) fail "Docker is not installed. Run: brew install --cask docker  (then open the Docker app)" ;;
        *)      fail "$t is not installed. Run: brew install $t" ;;
      esac
    fi
  done
  if [[ " $* " == *" docker "* ]]; then
    docker info >/dev/null 2>&1 || fail "Docker is not running. Open the Docker app and wait until it says it's running."
  fi
}

get_key() {
  if [ -z "${OPENAI_API_KEY:-}" ]; then
    read -r -s -p "Paste your OpenAI API key (hidden): " OPENAI_API_KEY; echo
  fi
  [ -n "$OPENAI_API_KEY" ] || fail "No OpenAI key given."
  export OPENAI_API_KEY
}

get_project() {
  PROJECT_ID="$(gcloud config get-value project 2>/dev/null || true)"
  if [ -z "$PROJECT_ID" ] || [ "$PROJECT_ID" = "(unset)" ]; then
    read -r -p "Your GCP project ID: " PROJECT_ID
    gcloud config set project "$PROJECT_ID"
  fi
  export TF_VAR_project_id="$PROJECT_ID"
  say "Using GCP project: $PROJECT_ID"
}

gcp_login() {
  if ! gcloud auth list --filter=status:ACTIVE --format="value(account)" 2>/dev/null | grep -q .; then
    say "Logging in to Google Cloud (a browser window will open)"
    gcloud auth login
  fi
  if ! gcloud auth application-default print-access-token >/dev/null 2>&1; then
    say "Giving Terraform access to your Google account (a browser window will open)"
    gcloud auth application-default login
  fi
}

check_files() {
  [ -f app/main.py ]        || fail "app/main.py not found"
  [ -f data/data.pdf ]      || fail "data/data.pdf not found"
  [ -f requirements.txt ]   || fail "requirements.txt not found"
  [ -f Dockerfile ]         || fail "Dockerfile not found"
}

deploy() {
  check_files
  need_tools gcloud terraform docker curl
  gcp_login
  get_project
  get_key
  export TF_VAR_image_tag="$TAG"
  IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${PREFIX}-repo/${PREFIX}-api:${TAG}"

  say "1/6 Enabling Google Cloud APIs"
  gcloud services enable artifactregistry.googleapis.com iam.googleapis.com \
    run.googleapis.com secretmanager.googleapis.com

  say "2/6 Creating the image registry and the secret holder"
  (cd terraform && terraform init -input=false >/dev/null \
    && terraform apply -auto-approve -input=false \
         -target=google_project_service.services \
         -target=google_artifact_registry_repository.lab \
         -target=google_secret_manager_secret.openai_key)

  say "3/6 Storing your OpenAI key in Secret Manager"
  printf "%s" "$OPENAI_API_KEY" | gcloud secrets versions add "$SECRET" --data-file=- >/dev/null

  say "4/6 Building and pushing the Docker image (first time takes a few minutes)"
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
  docker build --platform linux/amd64 -t "$IMAGE" . --push

  say "5/6 Deploying to Cloud Run"
  (cd terraform && terraform apply -auto-approve -input=false)

  APP_URL="$(cd terraform && terraform output -raw app_url)"

  say "6/6 Checking the app answers"
  for _ in $(seq 1 18); do
    if curl -fsS --max-time 30 "${APP_URL}/healthz" >/dev/null 2>&1; then
      printf "\n\033[1;32mYour app is live:  %s\033[0m\n" "$APP_URL"
      echo "Test from Terminal:"
      echo "  curl -sS -X POST ${APP_URL}/predict -H 'Content-Type: application/json' -d '{\"text\":\"What is dollar cost averaging?\"}'"
      echo
      echo "When you're done:  ./run.sh destroy"
      return 0
    fi
    printf "."
    sleep 10
  done
  echo
  fail "Deployed to $APP_URL but it isn't answering. See the logs with:
  gcloud run services logs read ${PREFIX}-api --region $REGION --limit 50"
}

local_run() {
  check_files
  need_tools docker
  get_key
  say "Building the Docker image"
  docker build -t rag-bot-api:local .
  say "Starting at http://localhost:8080  (Ctrl+C to stop)"
  docker run --rm -p 8080:8080 -e OPENAI_API_KEY="$OPENAI_API_KEY" rag-bot-api:local
}

destroy() {
  need_tools gcloud terraform
  gcp_login
  get_project
  say "Deleting everything on Google Cloud"
  (cd terraform && terraform init -input=false >/dev/null && terraform destroy -auto-approve -input=false)
  say "Done. Nothing is running on GCP anymore."
}

case "${1:-}" in
  deploy)  deploy ;;
  local)   local_run ;;
  destroy) destroy ;;
  *) echo "Usage: ./run.sh deploy | local | destroy"; exit 1 ;;
esac
