# Deploying Resolve on AWS (the Piece 6 cloud proof)

Goal: Resolve running on a real cloud host, answering through **AWS
Bedrock** (the `bedrock` provider), with **no API keys stored on the
box** — the instance borrows its own IAM role credentials. Expected
cost: the EC2 instance is free-tier eligible (t3.micro, 12 months);
Bedrock Nova Lite test traffic costs pennies. Tear down afterwards
and the whole proof costs effectively $0.

Everything below is console + SSH steps. Nothing here is automated on
purpose: the point is one real, understood deployment.

## 1. Enable the model (AWS console)

1. Sign in to the AWS console, region **US East (N. Virginia)**.
2. Go to **Amazon Bedrock → Model access** and request access to
   **Amazon Nova Lite** (`amazon.nova-lite-v1:0`). Approval is usually
   immediate for Amazon's own models.

## 2. Create the instance role (IAM)

1. **IAM → Roles → Create role → AWS service → EC2.**
2. Create and attach a policy with exactly one permission:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "bedrock:InvokeModel",
    "Resource": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-lite-v1:0"
  }]
}
```

3. Name the role `resolve-ec2-bedrock`.

## 3. Launch the instance (EC2)

1. **EC2 → Launch instance**: Amazon Linux 2023, **t3.micro**
   (free-tier eligible), 20 GB gp3 storage.
2. IAM instance profile: `resolve-ec2-bedrock`.
3. Security group: SSH (22) from **My IP** only; custom TCP **8000**
   from **My IP** only. Nothing public.
4. Launch with your key pair and note the public DNS name.

## 4. Install and configure (SSH into the instance)

```bash
sudo dnf install -y docker git
sudo systemctl enable --now docker
sudo usermod -aG docker ec2-user   # log out and back in after this
sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64" \
  -o /usr/local/bin/docker-compose && sudo chmod +x /usr/local/bin/docker-compose

git clone https://github.com/mattphamai/ai-engineer-portfolio.git
cd ai-engineer-portfolio/Resolve
```

Borrow the instance role's temporary credentials (no keys on disk —
these expire and rotate automatically):

```bash
TOKEN=$(curl -s -X PUT "http://169.254.169.254/latest/api/token" \
  -H "X-aws-ec2-metadata-token-ttl-seconds: 3600")
ROLE=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" \
  http://169.254.169.254/latest/meta-data/iam/security-credentials/)
curl -s -H "X-aws-ec2-metadata-token: $TOKEN" \
  http://169.254.169.254/latest/meta-data/iam/security-credentials/$ROLE
# export the three values it prints:
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_SESSION_TOKEN=...
export AWS_REGION=us-east-1
export LLM_PROVIDER=bedrock LLM_FALLBACKS=
```

## 5. Run it and prove it

```bash
docker-compose up -d --build
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ingest -H 'Content-Type: application/json' \
  -d '{"directory": "/app/data/sample_kb"}'
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How do I reset my password?"}'
```

Success looks like: the `/ask` JSON carries `"provider": "bedrock"`
with a cited answer. From your Mac, the same call works at
`http://<instance-public-dns>:8000/ask`.

## 6. Teardown (do this the same day)

1. `docker-compose down -v` on the instance.
2. **EC2 → Terminate instance.**
3. **IAM → delete the `resolve-ec2-bedrock` role** (optional; it has
   no keys and only works from an instance that no longer exists).

## Notes

- Session credentials from the metadata service last a few hours;
  re-export them if the provider starts returning 403s.
- The same provider works from anywhere else with ordinary
  `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` env vars — the
  instance-role route is used here so the deployment stores no keys.
- Local Kubernetes proof of the same stack: `k8s/` in this repo
  (see the Piece 6 section of the README).
