# Cloud Run version: Google runs the container for you, so no VM and no VM external IP
# (works when the org policy compute.vmExternalIpAccess blocks public IPs on VMs).

locals {
  image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.lab.repository_id}/${var.name_prefix}-api:${var.image_tag}"
}

# --- APIs (idempotent; safe if already enabled) ---

resource "google_project_service" "services" {
  for_each = toset([
    "artifactregistry.googleapis.com",
    "iam.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

# --- Private container registry ---

resource "google_artifact_registry_repository" "lab" {
  location      = var.region
  repository_id = "${var.name_prefix}-repo"
  description   = "RAG chatbot images (private)"
  format        = "DOCKER"

  depends_on = [google_project_service.services]
}

# --- Secret holder for the OpenAI key ---
# Terraform creates only the empty secret; run.sh adds the key with gcloud,
# so it never appears in these files or in the Terraform state.

resource "google_secret_manager_secret" "openai_key" {
  secret_id = "${var.name_prefix}-openai-key"
  replication {
    auto {}
  }
  depends_on = [google_project_service.services]
}

# --- Runtime identity (pull image + read the secret) ---

resource "google_service_account" "vm" {
  account_id   = "${var.name_prefix}-vm"
  display_name = "RAG chatbot API"
}

resource "google_artifact_registry_repository_iam_member" "vm_reader" {
  project    = var.project_id
  location   = var.region
  repository = google_artifact_registry_repository.lab.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.vm.email}"
}

resource "google_secret_manager_secret_iam_member" "vm_secret_reader" {
  secret_id = google_secret_manager_secret.openai_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.vm.email}"
}

# --- Cloud Run: 1) create the service  2) download the image  3) run the app ---

resource "google_cloud_run_v2_service" "api" {
  name                = "${var.name_prefix}-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false # lets `terraform destroy` remove it

  template {
    service_account = google_service_account.vm.email

    scaling {
      min_instance_count = 0 # scale to zero when idle: no cost between requests
      max_instance_count = 2
    }

    containers {
      image = local.image

      ports {
        container_port = 8080
      }

      env {
        name = "OPENAI_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.openai_key.secret_id
            version = "latest"
          }
        }
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }
    }
  }

  depends_on = [
    google_artifact_registry_repository_iam_member.vm_reader,
    google_secret_manager_secret_iam_member.vm_secret_reader,
  ]
}

# --- Public access: anyone with the URL can open the app ---

resource "google_cloud_run_v2_service_iam_member" "public" {
  name     = google_cloud_run_v2_service.api.name
  location = google_cloud_run_v2_service.api.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}
