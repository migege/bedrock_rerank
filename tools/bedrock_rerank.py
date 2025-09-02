from collections.abc import Generator
from typing import Any, Dict, List, Union, Optional

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage
from dify_plugin.entities.model.rerank import RerankDocument, RerankResult

from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)

from provider.get_bedrock_client import get_bedrock_client

import json


class BedrockRerankTool(Tool):

    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        try:
            # Extract parameters
            query = tool_parameters.get('query', '')
            documents_json = tool_parameters.get('documents', '[]')
            model_name = tool_parameters.get('model_name', '')
            top_k = int(tool_parameters.get('top_k', 10))

            aws_region = self.runtime.credentials.get('aws_region')
            aws_access_key_id = self.runtime.credentials.get('aws_access_key_id')
            aws_secret_access_key = self.runtime.credentials.get('aws_secret_access_key')

            if not query:
                yield self.create_text_message("Query cannot be empty")

            # Parse documents
            try:
                if isinstance(documents_json, str):
                    documents = json.loads(documents_json)
                else:
                    documents = documents_json

                # Ensure documents is a list of strings
                if isinstance(documents, list):
                    documents = [str(doc) for doc in documents]
                else:
                    yield self.create_text_message("Documents must be a JSON array")

            except json.JSONDecodeError:
                yield self.create_text_message("Invalid JSON format for documents")

            if not documents:
                yield self.create_text_message("No documents provided")

            credentials = {}
            credentials["aws_region"] = aws_region
            credentials["aws_access_key_id"] = aws_access_key_id
            credentials["aws_secret_access_key"] = aws_secret_access_key
            rerank_result = self._real_invoke(model=model_name, credentials=credentials, query=query, docs=documents, top_n=top_k)

            if rerank_result:
                # Format results
                ranked_docs = []
                for i, doc in enumerate(rerank_result.docs):
                    ranked_docs.append({"rank": i + 1, "document": doc.text, "score": doc.score, "index": doc.index})

                result = {"query": query, "total_documents": len(documents), "returned_documents": len(ranked_docs), "ranked_documents": ranked_docs}

                yield self.create_json_message(result)
            else:
                yield self.create_text_message("Failed to rerank documents")

        except Exception as e:
            yield self.create_text_message(f"Error during reranking: {str(e)}")

    def _real_invoke(
        self,
        model: str,
        credentials: dict,
        query: str,
        docs: list[str],
        score_threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        user: Optional[str] = None,
    ) -> RerankResult:
        """
        Invoke rerank model

        :param model: model name
        :param credentials: model credentials
        :param query: search query
        :param docs: docs for reranking
        :param score_threshold: score threshold
        :param top_n: top n
        :param user: unique user id
        :return: rerank result
        """

        if len(docs) == 0:
            return RerankResult(model=model, docs=docs)

        # initialize client
        bedrock_runtime = get_bedrock_client("bedrock-runtime", credentials)
        queries = [{"type": "TEXT", "textQuery": {"text": query}}]
        text_sources = []
        for text in docs:
            text_sources.append({
                "type": "INLINE",
                "inlineDocumentSource": {
                    "type": "TEXT",
                    "textDocument": {
                        "text": text,
                    },
                },
            })
        modelId = model
        region = credentials.get("aws_region")
        # region is a required field
        if not region:
            raise InvokeBadRequestError("aws_region is required in credentials")
        model_package_arn = f"arn:aws:bedrock:{region}::foundation-model/{modelId}"
        rerankingConfiguration = {
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "numberOfResults": top_n,
                "modelConfiguration": {
                    "modelArn": model_package_arn,
                },
            },
        }
        request_body = {"query": query, "documents": docs, "top_n": top_n, "api_version": 2}
        origin_response = bedrock_runtime.invoke_model(modelId=modelId, body=json.dumps(request_body))
        response_body_str = origin_response.get('body').read().decode('utf-8')
        response = json.loads(response_body_str)

        rerank_documents = []
        for result in response["results"]:
            # format document
            index = result["index"]
            rerank_document = RerankDocument(
                index=index,
                text=docs[index],
                score=result["relevance_score"],
            )

            # score threshold check
            if score_threshold is not None:
                if rerank_document.score >= score_threshold:
                    rerank_documents.append(rerank_document)
            else:
                rerank_documents.append(rerank_document)

        return RerankResult(model=model, docs=rerank_documents)
