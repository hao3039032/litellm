import os
from collections.abc import Sequence
from typing import Final

from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral

_IMAGE_BLOCK_TYPES: Final = frozenset({"image", "image_url"})


def _strip_image_model_ids() -> frozenset[str]:
    configured: Final = os.getenv("STRIP_IMAGE_MODELS", "")
    return frozenset(model_id.strip().lower() for model_id in configured.split(",") if model_id.strip())


_STRIP_IMAGE_MODEL_IDS: Final = _strip_image_model_ids()


def _should_strip_images(model: str) -> bool:
    return model.strip().lower() in _STRIP_IMAGE_MODEL_IDS


def _image_placeholder(model: str) -> str:
    return (
        f"[An image was originally attached here, but it was removed because "
        f"model {model} does not support image input.]"
    )


def _replace_image_block(block: object, placeholder: str) -> object:
    if not isinstance(block, dict):
        return block
    if block.get("type") in _IMAGE_BLOCK_TYPES:
        return {"type": "text", "text": placeholder}
    if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
        return {**block, "content": _replace_image_blocks(block["content"], placeholder)}
    return block


def _replace_image_blocks(blocks: Sequence[object], placeholder: str) -> Sequence[object]:
    return [_replace_image_block(block, placeholder) for block in blocks]


def _stripped_message(message: object, placeholder: str) -> object:
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return message
    return {**message, "content": _replace_image_blocks(message["content"], placeholder)}


def _strip_images_from_messages(messages: Sequence[object], model: str) -> Sequence[object]:
    placeholder: Final = _image_placeholder(model)
    return [_stripped_message(message, placeholder) for message in messages]


class StripImagesHandler(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,  # mutable-ok: CustomLogger.async_pre_call_hook's contract, the proxy passes the request body as a plain dict
        call_type: CallTypesLiteral,
    ) -> "Exception | str | dict | None":  # mutable-ok: the base class return contract
        model: Final = data.get("model") or ""
        messages: Final = data.get("messages")
        if not _should_strip_images(model) or not isinstance(messages, list):
            return data
        return {**data, "messages": _strip_images_from_messages(messages, model)}


proxy_handler_instance: Final = StripImagesHandler()
