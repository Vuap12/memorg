# Using your own model endpoint

Both the interactive CLI and the MCP server use the same provider settings.
Set the variables in the process environment or a local, untracked .env file
before starting either command. For a desktop MCP client, supply the variables
in the server environment. Restart the process after changing the configuration.

Use a separate MEMORG_DB_PATH for each embedding model. Vectors from different
models can be incompatible even if they have the same number of dimensions.

## OpenAI and compatible endpoints

The default provider is openai. Supply OPENAI_API_KEY. Without overrides, the
chat model is gpt-4o-mini and the embedding model is text-embedding-ada-002
with 1,536 dimensions. Set OPENAI_BASE_URL to the API root, including the v1
path when required. Use a key issued for that endpoint.

The endpoint must serve both chat completions and embeddings. Match the model
names and vector size to the ones your server actually serves. The examples
below assume the listed names and dimensions are already configured.

### vLLM

For a gateway routing chat and embedding requests to two vLLM deployments,
set the base URL to the gateway and provide its key through OPENAI_API_KEY.

~~~sh
export MEMORG_LLM_PROVIDER=openai
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export MEMORG_CHAT_MODEL=chat-local
export MEMORG_EMBEDDING_MODEL=embed-local
export MEMORG_EMBEDDING_DIM=768
export MEMORG_DB_PATH=vllm.db
memorg
~~~

### Ollama

For a local server that accepts unauthenticated requests, the SDK still
expects a nonempty key. Use a placeholder in that environment.

~~~sh
export MEMORG_LLM_PROVIDER=openai
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export OPENAI_API_KEY=local-only
export MEMORG_CHAT_MODEL=llama3.2
export MEMORG_EMBEDDING_MODEL=nomic-embed-text
export MEMORG_EMBEDDING_DIM=768
export MEMORG_DB_PATH=ollama.db
memorg-mcp
~~~

## Azure OpenAI

Set AZURE_OPENAI_API_KEY for the Azure resource and AZURE_OPENAI_API_VERSION
to the API version your resource supports. Supply the resource endpoint and
both deployment names. Memorg sends the deployment name for each operation
as its model, so chat and embeddings can use different deployments.

~~~sh
export MEMORG_LLM_PROVIDER=azure
export AZURE_OPENAI_ENDPOINT=https://example.openai.azure.com
export AZURE_OPENAI_CHAT_DEPLOYMENT=chat-deployment
export AZURE_OPENAI_EMBEDDING_DEPLOYMENT=embedding-deployment
export MEMORG_EMBEDDING_DIM=1536
export MEMORG_DB_PATH=azure.db
memorg
~~~

## Checking the index

MEMORG_EMBEDDING_DIM sets the expected vector size when opening the USearch
index. It does not resize model outputs. Use a positive integer matching the
embedding response. If an existing index has a different size, initialization
raises an error. Restore the original configuration to reopen that index or
choose a fresh database path.

Library applications can continue passing an explicit llm_client. The CLI
and MCP wrappers skip environment-based provider selection for an injected
client. To specify models and dimensions programmatically, see
[Library Usage](library-usage.md).
