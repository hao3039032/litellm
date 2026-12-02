import asyncio
from collections.abc import Coroutine
from contextlib import closing
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.responses.streaming_iterator import spawn_logging_task
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType

if TYPE_CHECKING:
    from litellm.llms.base_llm.google_genai.transformation import (
        BaseGoogleGenAIGenerateContentConfig,
    )
else:
    BaseGoogleGenAIGenerateContentConfig = Any

GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ: Final = PassThroughEndpointLogging()


def _run_sync_logging_coroutine(coroutine: Coroutine[object, None, None]) -> None:
    try:
        with closing(asyncio.new_event_loop()) as loop:
            try:
                loop.run_until_complete(coroutine)
            finally:
                pending: Final = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.run_until_complete(loop.shutdown_asyncgens())
                loop.run_until_complete(loop.shutdown_default_executor())
    except Exception as e:  # noqa: BLE001  # stream logging is best-effort and must never break the caller's stream
        coroutine.close()
        verbose_logger.error("Google GenAI sync streaming logging failed: %s", e)


def _enqueue_sync_logging_coroutine(coroutine: Coroutine[object, None, None]) -> None:
    try:
        GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(async_coroutine=coroutine)
    except Exception as e:  # noqa: BLE001  # stream logging is best-effort and must never break the caller's stream
        coroutine.close()
        verbose_logger.error("Google GenAI sync streaming logging enqueue failed: %s", e)


def _encode_google_genai_sse_event(event_lines: list[str]) -> bytes:
    return ("\n".join(event_lines) + "\n\n").encode("utf-8")


def _next_google_genai_sse_chunk(line_iter) -> bytes:
    event_lines: Final[list[str]] = []
    while True:
        try:
            line = next(line_iter)
        except StopIteration:
            if event_lines:
                return _encode_google_genai_sse_event(event_lines)
            raise
        if line == "":
            if event_lines:
                return _encode_google_genai_sse_event(event_lines)
            continue
        event_lines.append(line)


async def _anext_google_genai_sse_chunk(line_iter) -> bytes:
    event_lines: Final[list[str]] = []
    while True:
        try:
            line = await line_iter.__anext__()
        except StopAsyncIteration:
            if event_lines:
                return _encode_google_genai_sse_event(event_lines)
            raise
        if line == "":
            if event_lines:
                return _encode_google_genai_sse_event(event_lines)
            continue
        event_lines.append(line)


class BaseGoogleGenAIGenerateContentStreamingIterator:
    """
    Base class for Google GenAI Generate Content streaming iterators that provides common logic
    for streaming response handling and logging.
    """

    def __init__(
        self,
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: dict[str, object],
        model: str,
        custom_llm_provider: str,
        hidden_params: dict[str, object] | None = None,
    ):
        self.litellm_logging_obj = litellm_logging_obj
        self.request_body = request_body
        self.start_time = litellm_logging_obj.start_time
        self.collected_chunks: list[bytes] = []
        self.model = model
        self.custom_llm_provider = custom_llm_provider
        self.endpoint_type: Final = (
            EndpointType.VERTEX_AI
            if custom_llm_provider == litellm.LlmProviders.VERTEX_AI.value
            else EndpointType.GEMINI
        )
        self._hidden_params: dict[str, object] = hidden_params or {}
        self._streaming_logging_dispatched = False

    def _claim_streaming_logging_dispatch(self) -> bool:
        if litellm.disable_streaming_logging or self._streaming_logging_dispatched:
            return False
        self._streaming_logging_dispatched = True
        return True

    def _handle_sync_streaming_logging(self) -> None:
        """Dispatch on the logging worker when a loop is running, else run the coroutine to completion."""
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        end_time: Final = datetime.now()  # noqa: DTZ005  # naive to match the logging pipeline's start_time
        logging_coroutine: Final = PassThroughStreamingHandler.route_streaming_logging_to_handler(
            litellm_logging_obj=self.litellm_logging_obj,
            passthrough_success_handler_obj=GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ,
            url_route="/v1/generateContent",
            request_body=self.request_body or {},
            endpoint_type=self.endpoint_type,
            start_time=self.start_time,
            raw_bytes=list(self.collected_chunks),
            end_time=end_time,
            model=self.model,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            _run_sync_logging_coroutine(logging_coroutine)
            return
        _enqueue_sync_logging_coroutine(logging_coroutine)

    async def _handle_async_streaming_logging(
        self,
    ):
        """Handle the logging after all chunks have been collected."""
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        end_time: Final = datetime.now()
        spawn_logging_task(
            asyncio.get_running_loop(),
            PassThroughStreamingHandler.route_streaming_logging_to_handler(
                litellm_logging_obj=self.litellm_logging_obj,
                passthrough_success_handler_obj=GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ,
                url_route="/v1/generateContent",
                request_body=self.request_body or {},
                endpoint_type=self.endpoint_type,
                start_time=self.start_time,
                raw_bytes=self.collected_chunks,
                end_time=end_time,
                model=self.model,
            ),
            task_name="Google GenAI stream success log",
        )


class GoogleGenAIGenerateContentStreamingIterator(BaseGoogleGenAIGenerateContentStreamingIterator):
    """
    Streaming iterator specifically for Google GenAI generate content API.
    """

    def __init__(
        self,
        response,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig,
        litellm_metadata: dict,
        custom_llm_provider: str,
        request_body: dict[str, object] | None = None,
        hidden_params: dict[str, object] | None = None,
    ):
        super().__init__(
            litellm_logging_obj=logging_obj,
            request_body=request_body or {},
            model=model,
            custom_llm_provider=custom_llm_provider,
            hidden_params=hidden_params,
        )
        self.response = response
        self.model = model
        self.generate_content_provider_config = generate_content_provider_config
        self.litellm_metadata = litellm_metadata
        # Gemini streamGenerateContent uses SSE line framing; iter_sse_lines keeps
        # large inlineData payloads (e.g. image/jpeg) intact within one event.
        self.stream_iterator = iter_sse_lines(response.iter_text())

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk: Final = _next_google_genai_sse_chunk(self.stream_iterator)
            if self.litellm_logging_obj.completion_start_time is None:
                completion_start_time: Final = datetime.now()  # noqa: DTZ005  # naive to match the logging pipeline's start_time
                self.litellm_logging_obj.update_completion_start_time(completion_start_time=completion_start_time)
            self.collected_chunks.append(chunk)
            return chunk
        except StopIteration:
            if self._claim_streaming_logging_dispatch():
                self._handle_sync_streaming_logging()
            raise StopIteration

    def __aiter__(self):
        return self

    async def __anext__(self):
        # This should not be used for sync responses
        # If you need async iteration, use AsyncGoogleGenAIGenerateContentStreamingIterator
        raise NotImplementedError("Use AsyncGoogleGenAIGenerateContentStreamingIterator for async iteration")


class AsyncGoogleGenAIGenerateContentStreamingIterator(BaseGoogleGenAIGenerateContentStreamingIterator):
    """
    Async streaming iterator specifically for Google GenAI generate content API.
    """

    def __init__(
        self,
        response,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig,
        litellm_metadata: dict,
        custom_llm_provider: str,
        request_body: dict[str, object] | None = None,
        hidden_params: dict[str, object] | None = None,
    ):
        super().__init__(
            litellm_logging_obj=logging_obj,
            request_body=request_body or {},
            model=model,
            custom_llm_provider=custom_llm_provider,
            hidden_params=hidden_params,
        )
        self.response = response
        self.model = model
        self.generate_content_provider_config = generate_content_provider_config
        self.litellm_metadata = litellm_metadata
        # Gemini streamGenerateContent uses SSE line framing; aiter_sse_lines keeps
        # large inlineData payloads (e.g. image/jpeg) intact within one event.
        self.stream_iterator = aiter_sse_lines(response.aiter_text())

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk: Final = await _anext_google_genai_sse_chunk(self.stream_iterator)
            if self.litellm_logging_obj.completion_start_time is None:
                self.litellm_logging_obj.update_completion_start_time(completion_start_time=datetime.now())
            self.collected_chunks.append(chunk)
            return chunk
        except StopAsyncIteration:
            if self._claim_streaming_logging_dispatch():
                await self._handle_async_streaming_logging()
            raise StopAsyncIteration
