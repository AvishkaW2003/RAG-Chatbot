# Installation, security and recovery

## Local Windows installation

Use Python 3.13 and Git Bash from the repository root. The version constraints capture the direct packages from the evaluation environment. They do not pin every transitive wheel or attest to Linux compatibility.

~~~bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt -c constraints.txt
./.venv/Scripts/python.exe -m streamlit run app.py
~~~

For an existing environment install the dependencies without recreating the environment. Open http://127.0.0.1:8501 and keep the terminal open. Local mode shares a single private workspace on loopback. Anyone who can connect has full access. Never expose local mode through a proxy. Use only trusted local storage. Copy .env.example into .env only when creating a new configuration. Set LLM_PROVIDER explicitly. The embedding model is loaded on the first embedding operation. Preload its weights for an offline installation and set HF_HUB_OFFLINE=1. Supply a local Ollama service and installed model for generative answers. Structured queries can run without an LLM.

## Private staging

The Dockerfile runs as reader on Python 3.13 and defaults to OIDC. Build with docker build -t pdf-workspace . and mount the complete storage directory on a persistent local volume that supports OS locks and same-directory atomic replace. Do not replicate this service across independent disks. Use one replica, sticky WebSocket sessions and a trusted TLS reverse proxy. Preserve Host, Origin and WebSocket upgrade headers. Keep XSRF checks enabled and cap request sizes and rates at the proxy. Restrict inbound traffic to the proxy and outbound traffic to the selected identity service, approved model endpoints and DNS. Bake model weights into a private cache before disabling network downloads.

Configure the identity provider to allow only approved users. Restrict the tenant and register https://your-host/oauth2callback. Supply .streamlit/secrets.toml outside the image via a read-only secret mount. Replace every placeholder and generate a unique random cookie secret.

~~~toml
[auth]
redirect_uri = "https://your-host/oauth2callback"
cookie_secret = "replace-with-random-secret"
client_id = "registered-client"
client_secret = "from-secret-manager"
server_metadata_url = "https://provider/.well-known/openid-configuration"
~~~

~~~bash
docker run --rm --name pdf-workspace -p 127.0.0.1:8501:8501 --memory=6g --cpus=2 --pids-limit=256 --security-opt=no-new-privileges --cap-drop=ALL -v pdf-storage:/app/storage -v "$PWD/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" -e RAG_AUTH=oidc -e LLM_PROVIDER=ollama -e OLLAMA_BASE_URL=http://host.docker.internal:11434 pdf-workspace
~~~

The example assumes Docker Desktop and a reachable local backend. These resource bounds are starting values. Host sizing requires load tests. The Docker engine was unavailable during development. Check that both authentication and uploads work before using real documents.

## Trust boundaries

OIDC storage uses a hash of the verified issuer and subject. All indexing, routing, preview and chat operations use the current workspace. Do not accept caller-controlled file paths or configuration objects in a public API. The low-level Python classes assume a trusted operator. Streamlit session state holds credentials and attached PDF bytes. Saved conversations and extracted data are plaintext. Encrypt the volume and backups, restrict filesystem access and expire inactive sessions at the identity provider. Set retention and backup expiration with the data owner. Removing a PDF clears the workspace conversation. Revoke backups separately. The deleted document may remain in another session until rerun. No automatic expiry or immediate cross-session revocation guarantee is provided.

Cloud access requires an explicit sidebar selection and consent before generation. Direct Python use requires pipeline.cloud_allowed = True after authorization. Use Check model availability before cloud use. It contacts the selected service without sending passages. A successful key configuration check alone does not verify access. The app does not fail over to another provider.

PDFs run in-process. Upload checks, block parsing and the container limits reduce exposure but do not isolate parser faults or decompression bombs. Before accepting hostile public uploads, put extraction in a separate disposable worker with network disabled, deadlines and memory/CPU limits. The prompt treats document and history text as untrusted. The model has no tools. Text and citation checks do not guarantee factual truth or prevent all injection. Avoid exporting evaluation reports with sensitive source data.

## Snapshot migration and backup

1. Stop writers. Back up the entire storage directory, including hidden files and all vector generations, and retain the original PDFs separately. Copy the configuration and model revision identifier separately from credentials.
2. Legacy local IndexFlatIP files can be read through a restricted fixed-header reader. Only use trusted legacy files with the default MiniLM model. Legacy weights and extraction coverage cannot be verified retroactively. The first successful save changes the storage format. Do not run old and new binaries against the same store.
3. A schema 2 store uses a small vector_index.faiss anchor, a generation named vector_index.faiss.UUID containing raw float32 rows and checksummed chunks.json with the committed generation, model name, dimension, structure and chunks. The old generation is pruned after commit. Do not use faiss.read_index on the anchor. Checksums detect corruption, not malicious replacement.
4. A stale writer must reload before retrying. If verification fails, stop the app, quarantine the directory and restore a whole known-good backup. Validate a known page, count and citation after restart. An interrupted first write can leave an anchor without metadata. Inspect the backup before initializing a fresh directory. Never combine metadata and vectors from different copies.
5. For changed models, tokenizers, extraction or chunk boundaries, index from original PDFs in a new private directory. Validate counts, page coverage and retrieval. Switch the volume only after validation. Rollback restores both previous app and matching volume. A changed model under an unchanged repository name needs manual detection. Re-ingest separately per authorized user when migrating from local to OIDC mode.

## Operational checks and release conditions

- Check /_stcore/health for process liveness, then verify model readiness, storage, OCR and retrieval separately.
- Enable Developer diagnostics for a controlled session. Keep routes and source IDs private. Send aggregate timings and status counters to monitoring. Do not export question text, credentials or documents.
- Alert immediately on checksum failures or unauthorized access. Investigate provider errors above 2% or timeouts above 1% in 100 requests. Compare p95 latency, refusal rate, token usage and extraction failure rate to the previous seven days. Investigate a twofold increase or memory above 80% of quota for five minutes. These thresholds are provisional. External collection and alerting are not installed.
- Before release, run CI on the target platform, restore a backup in staging, sign in with two independent accounts, verify logout and deleted citations, test a malformed upload and an unavailable provider, and validate end-to-end answers in each supported language. Hold public release until the security review, representative held-out quality checks and load tests pass.
