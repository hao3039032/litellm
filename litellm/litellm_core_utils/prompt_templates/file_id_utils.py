import io
import mimetypes
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from os import PathLike
from pathlib import Path
from typing import Final, Protocol, cast  # noqa: TID251  # Existing casts retained unchanged in this pure move

from litellm import verbose_logger
from litellm.litellm_core_utils.batch_utils import InMemoryFile
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    iter_items,
    json_contains,
    require_attributes,
)
from litellm.litellm_core_utils.file_id_codec import (
    convert_b64_uid_to_unified_uid,
    get_original_file_id,
    is_base64_encoded_unified_file_id,
    is_model_embedded_id,
)
from litellm.types.llms.openai import (
    TOOL_CALL_OUTPUT_ITEM_TYPES,
    AllMessageValues,
    ChatCompletionFileObject,
)
from litellm.types.utils import (
    ExtractedFileData,
    FileTypes,
    SpecialEnums,
)


class _LooksUpWithDefault(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


class _LooksUp(Protocol):
    def get(self, key: object, /) -> object: ...


def _mapped_provider_file_id(model_file_id_mapping: object, file_id: str, model_id: object) -> object:
    file_id_by_model: Final = require_attributes(model_file_id_mapping, _LooksUpWithDefault, "get").get(file_id, {})
    return require_attributes(file_id_by_model, _LooksUp, "get").get(model_id)


def get_format_from_file_id(file_id: str | None) -> str | None:
    """
    Gets format from file id

    unified_file_id = litellm_proxy:{};unified_id,{}
    If not a unified file id, returns 'file' as default format
    """
    if not file_id:
        return None
    try:
        transformed_file_id: Final = convert_b64_uid_to_unified_uid(file_id)
        if transformed_file_id.startswith(SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value):
            match: Final = re.match(
                f"{SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value}:(.*?);unified_id",
                transformed_file_id,
            )
            if match:
                return match.group(1)

        return None
    except Exception:
        return None


def _direct_file_id(fields: Mapping[str, object]) -> str | None:
    file_id: Final = fields.get("file_id")
    return file_id if isinstance(file_id, str) and file_id else None


def _nested_file(part: Mapping[str, object]) -> Mapping[str, object] | None:
    return as_str_mapping(part.get("file")) if part.get("type") in ("file", "input_file") else None


def file_part_ids(part: Mapping[str, object]) -> tuple[str, ...]:
    direct: Final = _direct_file_id(part)
    nested: Final = _nested_file(part)
    nested_id: Final = _direct_file_id(nested) if nested is not None else None
    if nested_id is None or nested_id == direct:
        return (direct,) if direct else ()
    return (direct, nested_id) if direct else (nested_id,)


def _mapped_file_part(value: object, resolve: Callable[[str], object], *, chat_user: bool = False) -> object:
    part: Final = as_str_mapping(value)
    if part is None:
        return value
    direct: Final = _direct_file_id(part)
    mapped: Final = resolve(direct) if direct else None
    updated: Final = {**part, "file_id": mapped} if mapped and mapped != direct else part
    nested: Final = _nested_file(part)
    if nested is None or (file_id := _direct_file_id(nested)) is None:
        return updated
    provider_id: Final = resolve(file_id)
    media_format: Final = (
        nested.get("format", get_format_from_file_id(file_id)) if chat_user and part.get("type") == "file" else None
    )
    add_format: Final = bool(media_format) and "format" not in nested
    changed_nested: Final = bool(provider_id) and provider_id != file_id
    if not changed_nested and not add_format:
        return updated
    return {
        **updated,
        "file": {
            **nested,
            **({"file_id": provider_id} if changed_nested else {}),
            **({"format": media_format} if add_format else {}),
        },
    }


def _mapped_chat_message(
    message: AllMessageValues, model_id: str | None, mapping: Mapping[str, Mapping[str, str]]
) -> AllMessageValues:
    fields: Final = as_str_mapping(message)
    if fields is None or not isinstance((role := fields.get("role")), str):
        return message
    content: Final = fields.get("content")
    parts: Final = tuple(iter_items(fields["content"])) if isinstance(content, tuple) else as_object_list(content)
    if parts is None:
        return message

    def resolve(file_id: str) -> object:
        mapped: Final = mapping.get(file_id, {}).get(model_id) if model_id is not None else None
        return mapped or _responses_provider_file_id(file_id, None, None)

    mapped: Final = [_mapped_file_part(part, resolve, chat_user=role == "user") for part in parts]
    if all(before is after for before, after in zip(parts, mapped, strict=True)):
        return message
    return cast(AllMessageValues, {**fields, "content": mapped})  # cast-ok: only file references change


def update_messages_with_model_file_ids(
    messages: list[AllMessageValues],
    model_id: str | None,
    model_file_id_mapping: dict[str, dict[str, str]],
) -> list[AllMessageValues]:
    return [_mapped_chat_message(message, model_id, model_file_id_mapping) for message in messages]


def responses_file_id(part: Mapping[str, object]) -> str | None:
    return next(iter(file_part_ids(part)), None)


_RESPONSES_TOOL_OUTPUT_MEDIA_PART_TYPES: Final = frozenset(
    {
        "file",
        "input_file",
        "input_audio",
        "input_image",
        "image_url",
        "image",
        "computer_screenshot",
        "input_video_reference",
        "video_url",
    }
)


def _is_responses_tool_output_media_part(part: Mapping[str, object]) -> bool:
    kind: Final = part.get("type")
    return isinstance(kind, str) and kind in _RESPONSES_TOOL_OUTPUT_MEDIA_PART_TYPES


def _responses_file_container_keys(item: Mapping[str, object]) -> tuple[str, ...]:
    kind: Final = item.get("type")
    return ("content", "output") if isinstance(kind, str) and kind in TOOL_CALL_OUTPUT_ITEM_TYPES else ("content",)


def _responses_file_parts_in(value: object) -> Sequence[Mapping[str, object]]:
    fields: Final = as_str_mapping(value)
    if fields is not None:
        return (fields,)
    return tuple(part for item in as_object_list(value) or () if (part := as_str_mapping(item)) is not None)


def responses_input_file_parts(input: object) -> Iterator[tuple[str, Mapping[str, object]]]:
    for item in _responses_file_parts_in(input):
        yield "user", item
        for key in _responses_file_container_keys(item):
            for part in _responses_file_parts_in(item.get(key)):
                if key != "output" or _is_responses_tool_output_media_part(part):
                    yield ("tool" if key == "output" else "user"), part


def responses_input_file_ids(input: object) -> Iterator[str]:
    for _, part in responses_input_file_parts(input):
        yield from file_part_ids(part)


def _responses_provider_file_id(file_id: str, model_id: object, mapping: object) -> object:
    if mapping and model_id and json_contains(mapping, file_id):
        return _mapped_provider_file_id(mapping, file_id, model_id) or file_id
    if is_base64_encoded_unified_file_id(file_id):
        unified: Final = convert_b64_uid_to_unified_uid(file_id)
        return unified.split("llm_output_file_id,")[1].split(";")[0] if "llm_output_file_id," in unified else file_id
    return get_original_file_id(file_id) if is_model_embedded_id(file_id) else file_id


def _mapped_responses_file_container(
    value: object, transform: Callable[[object], object], *, tool_output: bool = False
) -> object:
    parts: Final = as_object_list(value)
    if parts is None:
        return _mapped_responses_file_part(value, transform, tool_output=tool_output)
    return [_mapped_responses_file_part(part, transform, tool_output=tool_output) for part in parts]


def _mapped_responses_file_part(
    value: object, transform: Callable[[object], object], *, tool_output: bool = False
) -> object:
    part: Final = as_str_mapping(value)
    if tool_output and (part is None or not _is_responses_tool_output_media_part(part)):
        return value
    return transform(value)


def _mapped_responses_file_item(value: object, transform: Callable[[object], object]) -> object:
    item: Final = as_str_mapping(transform(value))
    if item is None:
        return value
    return {
        **item,
        **{
            key: _mapped_responses_file_container(item[key], transform, tool_output=key == "output")
            for key in _responses_file_container_keys(item)
            if key in item
        },
    }


def map_responses_file_parts(value: object, transform: Callable[[object], object]) -> object:
    items: Final = as_object_list(value)
    if items is None:
        return value
    return [_mapped_responses_file_item(item, transform) for item in items]


def update_responses_input_with_model_file_ids(
    input: object,
    model_id: object = None,
    model_file_id_mapping: object = None,
) -> object:
    resolve: Final = partial(_responses_provider_file_id, model_id=model_id, mapping=model_file_id_mapping)
    return map_responses_file_parts(input, partial(_mapped_file_part, resolve=resolve))


def _decode_vector_store_ids_in_tools(
    tools: list[dict[str, object]] | None,
) -> list[dict[str, object]] | None:
    """
    Decodes unified (LiteLLM-managed) vector_store_ids in file_search tools to
    provider-native IDs.  Non-unified IDs are passed through unchanged.

    This runs unconditionally — no file-ID mapping is required.
    """
    if not tools or not isinstance(tools, list):
        return tools

    from litellm.llms.base_llm.managed_resources.utils import (
        is_base64_encoded_unified_id,
        parse_unified_id,
    )

    updated_tools: Final[list[dict[str, object]]] = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "file_search":
            updated_tools.append(tool)
            continue

        vector_store_ids = tool.get("vector_store_ids")
        if not isinstance(vector_store_ids, list):
            updated_tools.append(tool)
            continue

        decoded_ids: list[object] = []
        for vs_id in vector_store_ids:
            if not isinstance(vs_id, str) or not is_base64_encoded_unified_id(vs_id):
                decoded_ids.append(vs_id)
                continue

            parsed = parse_unified_id(vs_id)
            provider_resource_id = parsed.get("provider_resource_id") if parsed else None

            if not provider_resource_id:
                verbose_logger.warning(
                    "file_search tool contains unified vector_store_id '%s' that could "
                    "not be decoded to a provider resource ID — passing original ID. "
                    "Ensure the vector store was created via LiteLLM.",
                    vs_id,
                )
                decoded_ids.append(vs_id)
            else:
                decoded_ids.append(provider_resource_id)

        updated_tools.append({**tool, "vector_store_ids": decoded_ids})

    return updated_tools


def update_responses_tools_with_model_file_ids(
    tools: list[dict[str, object]] | None,
    model_id: object = None,
    model_file_id_mapping: object = None,
) -> list[dict[str, object]] | None:
    """
    Updates responses API tools with provider-specific file IDs.

    Pass 1 (always): decode unified vector_store_ids in file_search tools.
    Pass 2 (needs mapping): map code_interpreter container file_ids to provider IDs.

    Args:
        tools: The responses API tools parameter
        model_id: The model ID to use for looking up provider-specific file IDs
        model_file_id_mapping: Dictionary mapping litellm file IDs to provider file IDs
                               Format: {"litellm_file_id": {"model_id": "provider_file_id"}}
    """
    if not tools or not isinstance(tools, list):
        return tools

    # Pass 1: decode unified vector_store_ids (no mapping needed)
    tools = _decode_vector_store_ids_in_tools(tools) or tools

    # Pass 2: map code_interpreter file IDs (requires mapping)
    if not model_file_id_mapping or not model_id:
        return tools

    updated_tools: Final[list[dict[str, object]]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            updated_tools.append(tool)
            continue

        updated_tool = tool.copy()

        # Handle code_interpreter with container file_ids
        if tool.get("type") == "code_interpreter":
            container = tool.get("container")
            if isinstance(container, dict):
                container_file_ids = container.get("file_ids")
                if isinstance(container_file_ids, list):
                    updated_file_ids: list[object] = []
                    for file_id in container_file_ids:
                        if isinstance(file_id, str):
                            # Check if we have a mapping for this file ID
                            if json_contains(model_file_id_mapping, file_id):
                                # Map to provider-specific file ID
                                provider_file_id = (
                                    _mapped_provider_file_id(model_file_id_mapping, file_id, model_id) or file_id
                                )
                                updated_file_ids.append(provider_file_id)
                            else:
                                updated_file_ids.append(file_id)
                        else:
                            updated_file_ids.append(file_id)

                    # Update the tool with new file IDs
                    updated_container = container.copy()
                    updated_container["file_ids"] = updated_file_ids
                    updated_tool["container"] = updated_container

        updated_tools.append(updated_tool)

    return updated_tools


def extract_file_metadata(file_data: FileTypes) -> tuple[str | None, str | None]:
    """
    Resolve (filename, content_type) without reading the file body.

    Mirrors extract_file_data's metadata resolution but never calls .read(), so
    it stays O(1) on large uploads. Use this when only metadata is needed (batch
    detection, GCS object naming) and the body must remain a streamable Path/handle.
    """
    filename: str | None = None
    content_type: str | None = None
    file_content: object = None

    if isinstance(file_data, tuple):
        if len(file_data) == 2:
            filename, file_content = file_data
        elif len(file_data) == 3:
            filename, file_content, content_type = file_data
        elif len(file_data) == 4:
            filename, file_content, content_type, _ = file_data
    elif isinstance(file_data, InMemoryFile):
        filename = file_data.name
        content_type = file_data.content_type
    else:
        file_content = file_data

    if filename is None:
        if isinstance(file_content, PathLike):
            filename = Path(file_content).name
        elif isinstance(file_content, io.IOBase):
            name_attr: Final = getattr(file_content, "name", None)
            if isinstance(name_attr, str):
                filename = Path(name_attr).name

    if not content_type:
        guessed: Final = mimetypes.guess_type(filename)[0] if filename else None
        content_type = guessed or "application/octet-stream"

    return filename, content_type


def extract_file_data(file_data: FileTypes) -> ExtractedFileData:
    """
    Extracts and processes file data from various input formats.

    Args:
        file_data: Can be a tuple of (filename, content, [content_type], [headers]) or direct file content

    Returns:
        ExtractedFileData containing:
        - filename: Name of the file if provided
        - content: The file content in bytes
        - content_type: MIME type of the file
        - headers: Any additional headers
    """
    # Parse the file_data based on its type
    filename = None
    file_content = None
    content_type = None
    file_headers: Mapping[str, str] = {}

    if isinstance(file_data, tuple):
        if len(file_data) == 2:
            filename, file_content = file_data
        elif len(file_data) == 3:
            filename, file_content, content_type = file_data
        elif len(file_data) == 4:
            filename, file_content, content_type, file_headers = file_data
    elif isinstance(file_data, InMemoryFile):
        filename = file_data.name
        file_content = file_data
        content_type = file_data.content_type
    else:
        file_content = file_data
    # Convert content to bytes
    if isinstance(file_content, str):
        # Bare string inputs are rejected: when this helper runs in a proxy
        # request handler the string came from an attacker-controlled form
        # field, and opening it as a path is an arbitrary file read on the
        # proxy host. SDK callers who want to upload from a path should
        # either pass a pathlib.Path (a PathLike instance — see the branch
        # below) or open the file themselves and pass the handle / bytes.
        raise ValueError(
            "extract_file_data does not accept bare str inputs. Pass bytes, "
            "an open file handle, a (filename, content) tuple, or a "
            "pathlib.Path. To upload a local file from a path, call "
            "open(path, 'rb') yourself."
        )
    if isinstance(file_content, PathLike):
        # PathLike (pathlib.Path) is a Python-level type that HTTP form
        # values can't fabricate. Treat as a local file path for SDK
        # convenience.
        if filename is None:
            filename = Path(file_content).name
        with open(file_content, "rb") as f:
            content = f.read()
    elif isinstance(file_content, io.IOBase):
        # If it's a file-like object
        # Try to get filename from file handle if not already set
        if not filename and hasattr(file_content, "name"):
            filename = Path(file_content.name).name

        content = file_content.read()

        if isinstance(content, str):
            content = content.encode("utf-8")
        # Reset file pointer to beginning
        file_content.seek(0)
    elif isinstance(file_content, bytes):
        content = file_content
    else:
        raise ValueError(f"Unsupported file content type: {type(file_content)}")

    # Use provided content type or guess based on filename
    if not content_type:
        if filename:
            guessed_type: Final = mimetypes.guess_type(filename)[0]
            content_type = guessed_type if guessed_type else "application/octet-stream"
        else:
            content_type = "application/octet-stream"

    return ExtractedFileData(
        filename=filename,
        content=content,
        content_type=content_type,
        headers=file_headers,
    )


def get_image_mime_type_from_url(url: str) -> str | None:
    """
    Get mime type for common image URLs
    See gemini mime types: https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/image-understanding#image-requirements

    Supported by Gemini:
     application/pdf
    audio/mpeg
    audio/mp3
    audio/wav
    audio/ogg
    image/png
    image/jpeg
    image/webp
    text/plain
    video/mov
    video/mpeg
    video/mp4
    video/mpg
    video/avi
    video/wmv
    video/mpegps
    video/flv
    """
    from urllib.parse import urlparse

    url = url.lower()

    # Parse URL to extract path without query parameters
    # This handles URLs like: https://example.com/image.jpg?signature=...
    parsed: Final = urlparse(url)
    path: Final = parsed.path

    # Map file extensions to mime types
    mime_types: Final = {
        # Images
        (".jpg", ".jpeg"): "image/jpeg",
        (".png",): "image/png",
        (".webp",): "image/webp",
        # Videos
        (".mp4",): "video/mp4",
        (".mov",): "video/mov",
        (".mpeg", ".mpg"): "video/mpeg",
        (".avi",): "video/avi",
        (".wmv",): "video/wmv",
        (".mpegps",): "video/mpegps",
        (".flv",): "video/flv",
        # Audio
        (".mp3",): "audio/mp3",
        (".wav",): "audio/wav",
        (".mpeg",): "audio/mpeg",
        (".ogg",): "audio/ogg",
        # Documents
        (".pdf",): "application/pdf",
        (".txt",): "text/plain",
    }

    # Check each extension group against the URL
    for extensions, mime_type in mime_types.items():
        if any(path.endswith(ext) for ext in extensions):
            return mime_type

    return None


_get_image_mime_type_from_url = get_image_mime_type_from_url


_MP4_VIDEO_BRANDS: Final = frozenset(
    (b"isom", b"iso2", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"avc1", b"M4V ", b"dash", b"XAVC", b"MSNV")
)


def _sniffed_video_mime(content: bytes) -> str | None:
    if content[4:8] != b"ftyp":
        return None
    brand: Final = content[8:12]
    if brand == b"qt  ":
        return "video/mov"
    return "video/mp4" if brand in _MP4_VIDEO_BRANDS else None


def infer_content_type_from_url_and_content(
    url: str,
    content: bytes,
    current_content_type: str | None = None,
) -> str:
    """
    Infer content type from URL extension and binary content when content-type header is missing or generic.

    This helper implements a fallback strategy for determining MIME types when HTTP headers
    are missing or provide generic values (like binary/octet-stream). It's commonly used
    when processing images and documents from various sources (S3, URLs, etc.).

    Fallback Strategy:
    1. If current_content_type is valid (not None and not generic octet-stream), return it
    2. Try to infer from URL extension (handles query parameters)
    3. Try to detect from binary content signature (magic bytes)
    4. Raise ValueError if all methods fail

    Args:
        url: The URL of the content (used to extract file extension)
        content: The binary content (first ~100 bytes are sufficient for detection)
        current_content_type: The current content-type from headers (may be None or generic)

    Returns:
        str: The inferred MIME type (e.g., "image/png", "application/pdf")

    Raises:
        ValueError: If content type cannot be determined by any method

    Example:
        >>> content_type = infer_content_type_from_url_and_content(
        ...     url="https://s3.amazonaws.com/bucket/image.png?AWSAccessKeyId=123",
        ...     content=png_binary_data,
        ...     current_content_type="binary/octet-stream"
        ... )
        >>> print(content_type)
        "image/png"
    """
    from litellm.litellm_core_utils.token_counter import get_image_type

    media_type: Final = current_content_type.split(";", 1)[0].strip().lower() if current_content_type else None

    # If we have a valid content type that's not generic, use it
    if media_type and media_type not in [
        "binary/octet-stream",
        "application/octet-stream",
    ]:
        return media_type

    # Extension to MIME type mapping
    # Supports images, documents, and other common file types
    extension_to_mime: Final = {
        # Image formats
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
        # Video formats
        "mp4": "video/mp4",
        "mov": "video/mov",
        "webm": "video/webm",
        "mpeg": "video/mpeg",
        "mpg": "video/mpeg",
        "avi": "video/avi",
        "wmv": "video/wmv",
        "flv": "video/flv",
        # Document formats
        "pdf": "application/pdf",
        "csv": "text/csv",
        "doc": "application/msword",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xls": "application/vnd.ms-excel",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "html": "text/html",
        "txt": "text/plain",
        "md": "text/markdown",
    }

    # Try to infer from URL extension
    if url:
        extension: Final = url.split(".")[-1].lower().split("?")[0]  # Remove query params
        inferred_type: Final = extension_to_mime.get(extension)
        if inferred_type:
            return inferred_type

    # Try to detect from binary content signature (magic bytes)
    video_type: Final = _sniffed_video_mime(content)
    if video_type:
        return video_type
    if content:
        detected_type: Final = get_image_type(content[:100])
        if detected_type:
            type_to_mime: Final = {
                "png": "image/png",
                "jpeg": "image/jpeg",
                "gif": "image/gif",
                "webp": "image/webp",
                "heic": "image/heic",
            }
            if detected_type in type_to_mime:
                return type_to_mime[detected_type]

    # If all fallbacks failed, raise error
    raise ValueError(f"Unable to determine content type from URL: {url}. Response content-type: {current_content_type}")


def get_file_ids_from_messages(messages: list[AllMessageValues]) -> list[str]:
    """
    Gets file ids from messages
    """
    file_ids: Final[list[str]] = []
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content")
            if content:
                if isinstance(content, str):
                    continue
                for c in content:
                    if isinstance(c, dict) and c["type"] == "file":
                        file_object = cast(ChatCompletionFileObject, c)
                        file_object_file_field = file_object.get("file")
                        if not isinstance(file_object_file_field, dict):
                            # Content block has `type: "file"` but not the
                            # OpenAI Chat Completions shape. No file_id to
                            # extract, so skip instead of raising KeyError.
                            continue
                        file_id = file_object_file_field.get("file_id")
                        if file_id:
                            file_ids.append(file_id)
    return file_ids
