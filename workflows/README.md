# n8n workflow

Import [`n8n_inspection_workflow.json`](n8n_inspection_workflow.json) into n8n via **Workflows → Import from File**.

## Environment

Set these variables in the n8n runtime (not inside the workflow JSON):

```bash
INDUSTRIAL_AI_PROJECT_ROOT=/absolute/path/to/repo
INDUSTRIAL_AI_API_URL=http://host.docker.internal:8000
```

- `INDUSTRIAL_AI_PROJECT_ROOT` is used by the sample-file nodes.
- `INDUSTRIAL_AI_API_URL` is used by all API call nodes.
- For n8n running in Docker on Linux, `host.docker.internal` may require `--add-host=host.docker.internal:host-gateway`.

No API keys or machine-specific paths are embedded in the workflow.

## Manual triggers

The original manual paths are preserved:

- `Vision Trigger` → `Read Sample Image` → `Call Vision API` → `Format Vision Result`
- `RFQ Trigger` → `Read Sample RFQ` → `Call RFQ API` → `Format RFQ Result`

Use these for quick demos with the bundled sample image and RFQ PDF.

## Webhooks

### Vision

```bash
curl -X POST http://localhost:5678/webhook/industrial-ai/vision \
  -H 'Content-Type: application/json' \
  -d '{"imagePath":"/absolute/path/to/image.png"}'
```

The path can also be supplied as `?imagePath=...` or as `imagePath` in the JSON body.

### RFQ

```bash
curl -X POST http://localhost:5678/webhook/industrial-ai/rfq \
  -H 'Content-Type: application/json' \
  -d '{"rfqPath":"/absolute/path/to/rfq.pdf"}'
```

The path can also be supplied as `?rfqPath=...` or as `rfqPath` in the JSON body.

## Error handling

All four HTTP request nodes use `onError: continueErrorOutput`. Webhook flows route failures through `Format Webhook Vision Error` / `Format Webhook RFQ Error` and return HTTP 502 with a JSON error body. Manual flows return a formatted error item in the n8n execution output.

## Verification

`tests/test_n8n_workflow.py` checks that:

- both manual triggers and their paths exist,
- both webhook paths and success/error branches exist,
- error nodes are wired to response nodes,
- no absolute user-home path is embedded,
- all API URLs use `$env.INDUSTRIAL_AI_API_URL`.
