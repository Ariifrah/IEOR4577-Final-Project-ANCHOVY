variable "project_id" {
  description = "GCP project ID (student credits project)."
  type        = string
}

variable "region" {
  description = "Region for Artifact Registry and Cloud Run."
  type        = string
  default     = "us-central1"
}

variable "name_prefix" {
  description = "Short prefix for resource names."
  type        = string
  default     = "rag-bot"
}

variable "image_tag" {
  description = "Container image tag pushed to Artifact Registry (run.sh sets a new one each deploy)."
  type        = string
  default     = "v1"
}
