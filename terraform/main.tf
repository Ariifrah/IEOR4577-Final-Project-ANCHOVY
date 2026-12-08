locals {
  image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.lab.repository_id}/${var.name_prefix}-api:${var.image_tag}"
}

# --- APIs (idempotent; safe if already enabled) ---

resource "google_project_service" "services" {
  for_each = toset([
    "compute.googleapis.com",
    "artifactregistry.googleapis.com",
    "iam.googleapis.com",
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

# --- Runtime identity (pull from Artifact Registry) ---

resource "google_service_account" "vm" {
  account_id   = "${var.name_prefix}-vm"
  display_name = "RAG chatbot API VM"
}

resource "google_artifact_registry_repository_iam_member" "vm_reader" {
  project    = var.project_id
  location   = var.region
  repository = google_artifact_registry_repository.lab.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.vm.email}"
}

# --- Firewall: one API port ---

resource "google_compute_firewall" "api" {
  name    = "${var.name_prefix}-allow-${var.api_port}"
  network = "default"

  allow {
    protocol = "tcp"
    ports    = [tostring(var.api_port)]
  }

  source_ranges = [var.allow_cidr]
  target_tags   = ["${var.name_prefix}-api"]

  depends_on = [google_project_service.services]
}

# --- GCE VM (CPU only) + Docker pull/run on boot ---

resource "google_compute_instance" "api" {
  name         = "${var.name_prefix}-vm"
  machine_type = var.machine_type
  zone         = var.zone
  tags         = ["${var.name_prefix}-api"]

  boot_disk {
    initialize_params {
      image = var.boot_image
      size  = 20
      type  = "pd-balanced"
    }
  }

  network_interface {
    network = "default"
    access_config {} # ephemeral public IP for curl / browser
  }

  service_account {
    email  = google_service_account.vm.email
    scopes = ["cloud-platform"]
  }

  metadata_startup_script = <<-EOT
    #!/usr/bin/env bash
    set -euxo pipefail
    exec > >(tee -a /var/log/${var.name_prefix}-startup.log) 2>&1

    if ! command -v docker >/dev/null 2>&1; then
      curl -fsSL https://get.docker.com | sh
      systemctl enable --now docker
    fi

    # Auth to Artifact Registry via the VM service account.
    gcloud auth configure-docker ${var.region}-docker.pkg.dev --quiet

    docker pull "${local.image}"
    docker rm -f ${var.name_prefix}-api >/dev/null 2>&1 || true
    docker run -d --name ${var.name_prefix}-api --restart unless-stopped \
      -p "${var.api_port}:${var.api_port}" \
      -e PORT="${var.api_port}" \
      -e OPENAI_API_KEY="${var.openai_api_key}" \
      "${local.image}"
  EOT

  depends_on = [
    google_project_service.services,
    google_artifact_registry_repository_iam_member.vm_reader,
    google_compute_firewall.api,
  ]
}
