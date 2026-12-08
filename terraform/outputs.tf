output "artifact_registry_repo" {
  description = "Artifact Registry repository ID."
  value       = google_artifact_registry_repository.lab.repository_id
}

output "image" {
  description = "Full image reference to build/push (tag from var.image_tag)."
  value       = local.image
}

output "app_url" {
  description = "Public URL of the chatbot - submit this."
  value       = google_cloud_run_v2_service.api.uri
}

output "health_url" {
  value = "${google_cloud_run_v2_service.api.uri}/"  # /healthz is reserved by Cloud Run
}

output "predict_curl" {
  value = "curl -sS -X POST ${google_cloud_run_v2_service.api.uri}/predict -H 'Content-Type: application/json' -d '{\"text\":\"What is dollar cost averaging?\"}'"
}

output "secret_id" {
  description = "Secret Manager secret that holds the OpenAI key."
  value       = google_secret_manager_secret.openai_key.secret_id
}

output "destroy_reminder" {
  value = "When done, run: terraform destroy  (or ./run.sh destroy)"
}
