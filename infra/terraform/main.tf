terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = "accessrag", managed_by = "terraform" }
  }
}

variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "name" {
  type    = string
  default = "accessrag"
}

# Runs on an existing EKS cluster (for example the one from the OpsPilot repo).
variable "eks_oidc_provider_arn" {
  type        = string
  description = "OIDC provider ARN of the EKS cluster, for IRSA. Leave empty to skip the role."
  default     = ""
}

variable "k8s_namespace" {
  type    = string
  default = "accessrag"
}

data "aws_caller_identity" "me" {}

# ---------------- documents bucket ----------------

resource "aws_s3_bucket" "docs" {
  bucket        = "${var.name}-documents-${data.aws_caller_identity.me.account_id}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "docs" {
  bucket                  = aws_s3_bucket.docs.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "docs" {
  bucket = aws_s3_bucket.docs.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "docs" {
  bucket = aws_s3_bucket.docs.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "docs" {
  bucket = aws_s3_bucket.docs.id
  rule {
    id     = "expire-old-versions"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}

# ---------------- image registry ----------------

resource "aws_ecr_repository" "app" {
  name                 = var.name
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true
  image_scanning_configuration {
    scan_on_push = true
  }
}

# ---------------- IRSA role for the pods ----------------

data "aws_iam_policy_document" "s3_access" {
  statement {
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = ["${aws_s3_bucket.docs.arn}/*"]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.docs.arn]
  }
}

resource "aws_iam_policy" "s3_access" {
  name   = "${var.name}-s3-access"
  policy = data.aws_iam_policy_document.s3_access.json
}

module "irsa" {
  count   = var.eks_oidc_provider_arn == "" ? 0 : 1
  source  = "terraform-aws-modules/iam/aws//modules/iam-role-for-service-accounts-eks"
  version = "~> 5.47"

  role_name        = "${var.name}-pods"
  role_policy_arns = { s3 = aws_iam_policy.s3_access.arn }
  oidc_providers = {
    main = {
      provider_arn               = var.eks_oidc_provider_arn
      namespace_service_accounts = ["${var.k8s_namespace}:${var.name}"]
    }
  }
}

output "bucket" {
  value = aws_s3_bucket.docs.bucket
}

output "ecr_repository_url" {
  value = aws_ecr_repository.app.repository_url
}

output "irsa_role_arn" {
  value = var.eks_oidc_provider_arn == "" ? null : module.irsa[0].iam_role_arn
}
