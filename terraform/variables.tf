variable "project_id" {
  description = "GCP project ID (student credits project)."
  type        = string
}

variable "region" {
  description = "Region for Artifact Registry (and related resources)."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "Zone for the VM."
  type        = string
  default     = "us-central1-a"
}

variable "name_prefix" {
  description = "Short prefix for resource names."
  type        = string
  default     = "rag-bot"
}

variable "machine_type" {
  description = "GCE machine type (CPU is enough: the LLM runs remotely at OpenAI)."
  type        = string
  default     = "e2-small"
}

variable "boot_image" {
  description = "Standard Debian image (includes the gcloud CLI)."
  type        = string
  default     = "debian-cloud/debian-12"
}

variable "api_port" {
  description = "Host/container port for the API."
  type        = number
  default     = 8080
}

variable "image_tag" {
  description = "Container image tag pushed to Artifact Registry."
  type        = string
  default     = "v1"
}

variable "allow_cidr" {
  description = "Who may hit the API. Lab default is open; tighten for real use."
  type        = string
  default     = "0.0.0.0/0"
}

variable "openai_api_key" {
  description = "OpenAI API key. Do NOT put it in terraform.tfvars; use: export TF_VAR_openai_api_key=\"sk-...\""
  type        = string
  sensitive   = true
}
