output "artifact_registry_repo" {
  description = "Artifact Registry repository ID."
  value       = google_artifact_registry_repository.lab.repository_id
}

output "image" {
  description = "Full image reference to build/push (tag from var.image_tag)."
  value       = local.image
}

output "instance_name" {
  value = google_compute_instance.api.name
}

output "external_ip" {
  description = "Public IP for curl demos."
  value       = google_compute_instance.api.network_interface[0].access_config[0].nat_ip
}

output "app_url" {
  description = "Chat web page - submit this URL."
  value       = "http://${google_compute_instance.api.network_interface[0].access_config[0].nat_ip}:${var.api_port}/"
}

output "health_url" {
  value = "http://${google_compute_instance.api.network_interface[0].access_config[0].nat_ip}:${var.api_port}/healthz"
}

output "predict_curl" {
  value = "curl -sS -X POST http://${google_compute_instance.api.network_interface[0].access_config[0].nat_ip}:${var.api_port}/predict -H 'Content-Type: application/json' -d '{\"text\":\"What is this document about?\"}'"
}

output "destroy_reminder" {
  value = "Idle VMs burn credits — run: terraform destroy"
}
