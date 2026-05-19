# LLM Wiki — Azure AI Foundry + Azure AI Search Setup

This guide walks through deploying LLM Wiki with Azure services replacing the
local-only defaults (SQLite FTS5, local filesystem, opendataloader-pdf OCR).

## What changes with Azure

| Component | Default | With Azure |
|-----------|---------|------------|
| Search | SQLite FTS5 (keyword-only) | Azure AI Search — hybrid vector + BM25 + semantic reranking |
| Embeddings | None | Azure OpenAI `text-embedding-3-small` via Azure AI Foundry |
| PDF extraction | opendataloader-pdf (Rust) | Azure Document Intelligence `prebuilt-layout` (tables, figures, layout) |
| File storage | Local filesystem / S3 | Azure Blob Storage with SAS URLs |

All Azure services are **optional and additive**. The app works without them —
set `AZURE_SEARCH_ENABLED=false` and `STORAGE_BACKEND=local` to stay fully local.

---

## Prerequisites

- Azure subscription
- Azure CLI: `az login`
- Python 3.11+ and Node.js 20+

---

## Step 1 — Provision Azure resources

Run these commands or create resources via the Azure Portal.

```bash
RESOURCE_GROUP=llmwiki-rg
LOCATION=eastus
STORAGE_ACCOUNT=llmwikistorage       # globally unique, 3–24 lowercase alphanumeric
SEARCH_SERVICE=llmwiki-search        # globally unique
OPENAI_RESOURCE=llmwiki-openai       # Azure OpenAI resource name
DOC_INTEL_RESOURCE=llmwiki-docintell

# Resource group
az group create --name $RESOURCE_GROUP --location $LOCATION

# Azure Blob Storage
az storage account create \
  --name $STORAGE_ACCOUNT \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION \
  --sku Standard_LRS \
  --kind StorageV2

az storage container create \
  --name llmwiki-documents \
  --account-name $STORAGE_ACCOUNT

# Azure AI Search (Standard tier required for semantic ranking)
az search service create \
  --name $SEARCH_SERVICE \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION \
  --sku standard

# Azure OpenAI (Azure AI Foundry)
az cognitiveservices account create \
  --name $OPENAI_RESOURCE \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION \
  --kind OpenAI \
  --sku S0

# Deploy the embedding model
az cognitiveservices account deployment create \
  --name $OPENAI_RESOURCE \
  --resource-group $RESOURCE_GROUP \
  --deployment-name text-embedding-3-small \
  --model-name text-embedding-3-small \
  --model-version "1" \
  --model-format OpenAI \
  --sku-capacity 120 \
  --sku-name Standard

# Azure Document Intelligence
az cognitiveservices account create \
  --name $DOC_INTEL_RESOURCE \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION \
  --kind FormRecognizer \
  --sku S0
```

---

## Step 2 — Retrieve credentials

```bash
# Storage connection string
az storage account show-connection-string \
  --name $STORAGE_ACCOUNT \
  --resource-group $RESOURCE_GROUP \
  --query connectionString -o tsv

# Search admin key
az search admin-key show \
  --service-name $SEARCH_SERVICE \
  --resource-group $RESOURCE_GROUP \
  --query primaryKey -o tsv

# Azure OpenAI endpoint + key
az cognitiveservices account show \
  --name $OPENAI_RESOURCE \
  --resource-group $RESOURCE_GROUP \
  --query properties.endpoint -o tsv

az cognitiveservices account keys list \
  --name $OPENAI_RESOURCE \
  --resource-group $RESOURCE_GROUP \
  --query key1 -o tsv

# Document Intelligence endpoint + key
az cognitiveservices account show \
  --name $DOC_INTEL_RESOURCE \
  --resource-group $RESOURCE_GROUP \
  --query properties.endpoint -o tsv

az cognitiveservices account keys list \
  --name $DOC_INTEL_RESOURCE \
  --resource-group $RESOURCE_GROUP \
  --query key1 -o tsv
```

---

## Step 3 — Configure the application

```bash
cp .env.azure.example .env
```

Edit `.env` and fill in the values from Step 2:

```ini
# Azure AI Foundry
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small

# Azure AI Search
AZURE_SEARCH_ENDPOINT=https://<your-search>.search.windows.net
AZURE_SEARCH_API_KEY=<admin-key>
AZURE_SEARCH_ENABLED=true

# Azure Document Intelligence
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=https://<your-di>.cognitiveservices.azure.com/
AZURE_DOCUMENT_INTELLIGENCE_API_KEY=<key>
PDF_BACKEND=azure_document_intelligence

# Azure Blob Storage
AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=https;AccountName=...
STORAGE_BACKEND=azure_blob
```

---

## Step 4 — Install dependencies and run

```bash
# API
cd api
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000 --reload

# MCP server (new terminal)
cd mcp
pip install -r requirements.txt
python -m local_server ~/research

# Web (new terminal)
cd web
npm install
npm run dev
```

Or with Docker:

```bash
docker compose -f docker-compose.yml -f docker-compose.azure.yml up --build
```

---

## Step 5 — Connect Claude

```bash
./llmwiki mcp-config ~/research
```

Paste the output into your Claude Desktop / Claude Code config.
The MCP server will use Azure AI Search for hybrid vector + BM25 search automatically.

---

## Architecture with Azure

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────────┐
│   Next.js    │────▶│   FastAPI    │────▶│  Azure Blob Storage  │
│   Frontend   │     │   Backend    │     │  (file storage)      │
└──────────────┘     └──────┬───────┘     └──────────────────────┘
                            │
              ┌─────────────┼──────────────┐
              │             │              │
   ┌──────────▼───┐  ┌──────▼──────┐  ┌───▼─────────────────────┐
   │  SQLite DB   │  │ Azure AI    │  │ Azure Document          │
   │  (metadata)  │  │ Search      │  │ Intelligence            │
   └──────────────┘  │ (chunks +   │  │ (PDF/table extraction)  │
                     │  vectors)   │  └─────────────────────────┘
                     └──────┬──────┘
                            │ uses
                     ┌──────▼──────┐
                     │ Azure AI    │
                     │ Foundry     │
                     │ (embeddings)│
                     └─────────────┘
                            │
                     ┌──────▼───────┐
                     │  MCP Server  │◀──── Claude Desktop / Code
                     │ (hybrid      │
                     │  search)     │
                     └─────────────┘
```

---

## How search works

When `AZURE_SEARCH_ENABLED=true`:

1. **Document ingestion**: each chunk is embedded via Azure OpenAI and uploaded
   to Azure AI Search alongside the raw text.
2. **Query**: the search query is embedded, then a hybrid RRF (Reciprocal Rank
   Fusion) query runs BM25 keyword scoring + HNSW vector similarity in parallel.
3. **Semantic reranking**: Azure AI Search's semantic ranker re-scores the top
   results using a cross-encoder to push the most relevant chunks to the top.
4. **Result**: Claude sees the reranked chunks with page numbers, breadcrumbs,
   and relevance scores.

When `AZURE_SEARCH_ENABLED=false` (default), SQLite FTS5 (porter stemming) is
used — this works well for keyword queries but has no semantic understanding.

---

## Cost estimation (Azure, as of 2025)

| Service | SKU | Approximate cost |
|---------|-----|-----------------|
| Azure AI Search | Standard S1 | ~$250/month |
| Azure OpenAI embeddings | text-embedding-3-small | ~$0.02 / 1M tokens |
| Azure Document Intelligence | S0 | ~$1.50 / 1000 pages |
| Azure Blob Storage | Standard LRS | ~$0.018 / GB / month |

For a personal research setup (hundreds of documents, light usage), estimated
monthly cost is under $30 if you use Azure AI Search Basic SKU (no semantic
ranking) and embed documents on first ingest only.

---

## Troubleshooting

**`ResourceNotFoundError` on search**: The Azure AI Search index is created
automatically on first document ingest. If you haven't ingested any documents
yet, the index doesn't exist. Ingest at least one document first.

**`AuthenticationError` on embeddings**: Check that `AZURE_OPENAI_ENDPOINT`
ends with a trailing `/` and that the deployment name in
`AZURE_OPENAI_EMBEDDING_DEPLOYMENT` matches exactly what you created in Step 1.

**Document Intelligence returns empty pages**: The `prebuilt-layout` model
requires a Standard (S0) tier resource. Free (F0) tier is limited to 2 pages
per document.

**Storage `403 Forbidden` on SAS URLs**: SAS tokens are generated using the
account key. If you rotated the storage account key after setting `AZURE_STORAGE_CONNECTION_STRING`, update the `.env` with the new connection string.
