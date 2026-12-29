"""ComfyUI nodes for the Magi 2 API.

The nodes call MuAPI directly, so this custom node pack has no dependency on a
Python SDK. Endpoints exposed:

* magi-2-text-to-video
* magi-2-image-to-video
* magi-2-reference-to-video (image, video and audio references)
* magi-2-spicy-text-to-video, -image-to-video and -reference-to-video

Endpoint IDs can be overridden with MAGI2_T2V_ENDPOINT, MAGI2_I2V_ENDPOINT
and MAGI2_REF_ENDPOINT.
"""

import io
import json
import mimetypes
import os
import tempfile
import time

import numpy as np
import requests
import torch
from PIL import Image


BASE_URL = os.getenv("MAGI2_API_BASE_URL", "https://api.muapi.ai/api/v1")
POLL_INTERVAL = 5
MAX_WAIT = 1800

VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")
AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus")

_NONE_CHOICE = "(none)"
_RESOLUTIONS = ["1080p", "720p", "540p"]
_ASPECT_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]


def _input_directory():
    try:
        import folder_paths

        return folder_paths.get_input_directory()
    except Exception:
        return None


def _list_input_files(extensions):
    """Return ComfyUI input files suitable for a dropdown widget."""
    input_dir = _input_directory()
    if not input_dir or not os.path.isdir(input_dir):
        return [_NONE_CHOICE]
    try:
        names = [
            name
            for name in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, name))
            and name.lower().endswith(extensions)
        ]
    except OSError:
        return [_NONE_CHOICE]
    return [_NONE_CHOICE] + sorted(names)


def _load_api_key(api_key_input=""):
    """Resolve a key from the node, environment, or MuAPI CLI config."""
    if api_key_input and str(api_key_input).strip():
        return str(api_key_input).strip()

    for env_name in ("MUAPI_API_KEY", "MAGI2_API_KEY"):
        value = os.getenv(env_name, "").strip()
        if value:
            return value

    config_path = os.path.expanduser("~/.muapi/config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                config = json.load(handle)
            value = config.get("api_key") or config.get("MUAPI_API_KEY") or ""
            if str(value).strip():
                return str(value).strip()
        except (OSError, ValueError, TypeError):
            pass

    raise RuntimeError(
        "No MuAPI key found. Paste one into the API Key node, set MUAPI_API_KEY, "
        "or run `muapi auth configure --api-key YOUR_KEY`."
    )


def _api_url(endpoint):
    return f"{BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"


def _check_response(response):
    if response.status_code == 401:
        raise RuntimeError("MuAPI authentication failed. Check the API key.")
    if response.status_code == 402:
        raise RuntimeError("MuAPI rejected the request because the account lacks credits.")
    if response.status_code == 429:
        raise RuntimeError("MuAPI rate limit reached. Retry the workflow later.")
    if response.ok:
        return

    try:
        detail = response.json()
    except ValueError:
        detail = response.text[:500]
    raise RuntimeError(f"MuAPI HTTP {response.status_code}: {detail}")


def _submit(api_key, endpoint, payload):
    try:
        response = requests.post(
            _api_url(endpoint),
            headers={"x-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=120,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not submit the MuAPI request: {exc}") from exc

    _check_response(response)
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("MuAPI returned a non-JSON submission response.") from exc

    request_id = data.get("request_id") or data.get("id")
    if not request_id:
        raise RuntimeError(f"MuAPI submission did not include request_id: {data}")
    return str(request_id)


def _poll(api_key, request_id):
    deadline = time.time() + MAX_WAIT
    while time.time() < deadline:
        try:
            response = requests.get(
                _api_url(f"predictions/{request_id}/result"),
                headers={"x-api-key": api_key},
                timeout=60,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not poll MuAPI request {request_id}: {exc}") from exc

        _check_response(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("MuAPI returned a non-JSON polling response.") from exc

        status = str(data.get("status", "")).strip().lower()
        print(f"[Magi 2] {status or 'unknown'} — {request_id}")
        if status in {"completed", "complete", "succeeded", "success", "done"}:
            return data
        if status in {"failed", "failure", "error", "cancelled", "canceled"}:
            error = data.get("error") or data.get("message") or data
            raise RuntimeError(f"Magi 2 generation failed: {error}")

        time.sleep(POLL_INTERVAL)

    raise RuntimeError(f"Timed out waiting for Magi 2 request {request_id}.")


def _output_value(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        for key in ("url", "video_url", "image_url", "file_url", "output"):
            found = _output_value(value.get(key))
            if found:
                return found
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _output_value(item)
            if found:
                return found
    return None


def _output_url(result):
    for key in ("outputs", "output", "video_url", "url", "file_url"):
        found = _output_value(result.get(key))
        if found:
            return found
    raise RuntimeError(f"MuAPI result did not contain an output URL: {result}")


def _image_url(result):
    for key in ("outputs", "output", "image_url", "sheet_url", "url", "file_url"):
        found = _output_value(result.get(key))
        if found:
            return found
    raise RuntimeError(f"MuAPI result did not contain an image URL: {result}")


def _download_image(url):
    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content)).convert("RGB")
        array = np.asarray(image).astype(np.float32) / 255.0
        return torch.from_numpy(array).unsqueeze(0)
    except (OSError, ValueError, requests.RequestException) as exc:
        raise RuntimeError(f"Could not download image output: {exc}") from exc


def _first_frame(video_url):
    """Download the generated video and return its first frame as IMAGE."""
    temp_path = None
    try:
        import cv2

        response = requests.get(video_url, timeout=180, stream=True)
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
            temp_path = handle.name
            for chunk in response.iter_content(1024 * 32):
                if chunk:
                    handle.write(chunk)

        capture = cv2.VideoCapture(temp_path)
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError("the downloaded video had no readable first frame")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(rgb).unsqueeze(0)
    except Exception as exc:
        print(f"[Magi 2] Could not decode first frame: {exc}")
        return torch.zeros(1, 64, 64, 3)
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _image_bytes(image_tensor):
    if image_tensor is None:
        raise ValueError("An image input is required.")
    tensor = image_tensor.detach() if hasattr(image_tensor, "detach") else image_tensor
    if getattr(tensor, "dim", lambda: 0)() == 4:
        tensor = tensor[0]
    array = tensor.cpu().numpy() if hasattr(tensor, "cpu") else np.asarray(tensor)
    if array.ndim != 3:
        raise ValueError("Expected a ComfyUI IMAGE tensor with shape [H, W, C].")
    array = array.astype(np.float32)
    if array.size and float(np.max(array)) > 1.0:
        array /= 255.0
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] < 3:
        raise ValueError("The image input must have at least one color channel.")
    array = np.clip(array[..., :3], 0.0, 1.0)
    buffer = io.BytesIO()
    Image.fromarray((array * 255.0).round().astype(np.uint8), "RGB").save(
        buffer, format="JPEG", quality=95
    )
    buffer.seek(0)
    return buffer


def _upload_image(api_key, image_tensor):
    buffer = _image_bytes(image_tensor)
    try:
        response = requests.post(
            _api_url("upload_file"),
            headers={"x-api-key": api_key},
            files={"file": ("image.jpg", buffer, "image/jpeg")},
            timeout=180,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not upload image to MuAPI: {exc}") from exc
    _check_response(response)
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("MuAPI returned a non-JSON image upload response.") from exc
    url = _output_value(data)
    if not url:
        raise RuntimeError(f"MuAPI image upload did not return a URL: {data}")
    return url


def _resolve_media_ref(api_key, reference, kind):
    """Resolve a URL or local ComfyUI/input path to a remote URL."""
    import pathlib

    if not reference or not str(reference).strip() or reference == _NONE_CHOICE:
        return None
    reference = str(reference).strip().strip('"').strip("'")
    if reference.lower().startswith(("http://", "https://")):
        return reference

    path = pathlib.Path(os.path.expanduser(reference))
    if not path.is_file():
        input_dir = _input_directory()
        if input_dir:
            candidate = pathlib.Path(input_dir) / reference
            if candidate.is_file():
                path = candidate
    if not path.is_file():
        raise RuntimeError(
            f"{kind.title()} reference not found: {reference!r}. Use an http(s) URL, "
            "an absolute path, or a file in ComfyUI/input."
        )

    mime = mimetypes.guess_type(path.name)[0]
    if not mime:
        mime = "video/mp4" if kind == "video" else "audio/mpeg"
    try:
        with path.open("rb") as handle:
            response = requests.post(
                _api_url("upload_file"),
                headers={"x-api-key": api_key},
                files={"file": (path.name, handle, mime)},
                timeout=600,
            )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not upload {kind} reference: {exc}") from exc
    _check_response(response)
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError(f"MuAPI returned a non-JSON {kind} upload response.") from exc
    url = _output_value(data)
    if not url:
        raise RuntimeError(f"MuAPI {kind} upload did not return a URL: {data}")
    return url


_ENDPOINTS = {
    "t2v": os.getenv("MAGI2_T2V_ENDPOINT", "magi-2-text-to-video"),
    "i2v": os.getenv("MAGI2_I2V_ENDPOINT", "magi-2-image-to-video"),
    "ref": os.getenv("MAGI2_REF_ENDPOINT", "magi-2-reference-to-video"),
    "spicy_t2v": os.getenv("MAGI2_SPICY_T2V_ENDPOINT", "magi-2-spicy-text-to-video"),
    "spicy_i2v": os.getenv("MAGI2_SPICY_I2V_ENDPOINT", "magi-2-spicy-image-to-video"),
    "spicy_ref": os.getenv("MAGI2_SPICY_REF_ENDPOINT", "magi-2-spicy-reference-to-video"),
}


def _generation_options(
    aspect_ratio,
    duration,
    generate_audio,
    seed,
    resolution="1080p",
):
    """Build the shared Magi generation options (540p-1080p output, 4-30 s clips)."""
    payload = {
        "aspect_ratio": aspect_ratio,
        "duration": int(duration),
        "generate_audio": bool(generate_audio),
        "resolution": resolution,
    }
    if seed is not None and int(seed) >= 0:
        payload["seed"] = int(seed)
    return payload


def _resolution_input():
    # Listed as an optional input so widget order in saved workflows is unchanged.
    return (_RESOLUTIONS, {"default": "1080p"})


def _generation_inputs():
    return {
        "aspect_ratio": (_ASPECT_RATIOS, {"default": "16:9"}),
        "duration": ("INT", {"default": 5, "min": 4, "max": 30, "step": 1}),
        "generate_audio": ("BOOLEAN", {"default": True}),
        "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
    }


class _Magi2GenerationNode:
    PREFIX = ""

    def _complete(self, api_key, endpoint, payload, label):
        print(f"[{label}] Submitting to {endpoint}...")
        request_id = _submit(api_key, endpoint, payload)
        result = _poll(api_key, request_id)
        video_url = _output_url(result)
        print(f"[{label}] Done — request_id={request_id}")
        return video_url, _first_frame(video_url), request_id


class Magi2ApiKey:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "MuAPI key. Get one at muapi.ai → Dashboard → API Keys.",
                    },
                )
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("api_key",)
    FUNCTION = "run"
    CATEGORY = "🌱 Magi 2"

    def run(self, api_key):
        return (_load_api_key(api_key),)


class Magi2TextToVideo(_Magi2GenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": (
                "STRING",
                {
                    "multiline": True,
                    "default": "A cinematic aerial shot of a futuristic city at dusk, volumetric lighting",
                },
            )
        }
        required.update(_generation_inputs())
        return {
            "required": required,
            "optional": {
                "api_key": ("STRING", {"multiline": False, "default": ""}),
                "resolution": _resolution_input(),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🌱 Magi 2"

    def run(
        self,
        prompt,
        aspect_ratio,
        duration,
        generate_audio,
        seed,
        api_key="",
        resolution="1080p",
    ):
        payload = {
            "prompt": (prompt or "").strip(),
            **_generation_options(
                aspect_ratio,
                duration,
                generate_audio,
                seed,
                resolution,
            ),
        }
        return self._complete(
            _load_api_key(api_key),
            _ENDPOINTS[self.PREFIX + "t2v"],
            payload,
            "Magi 2 T2V",
        )


class Magi2ImageToVideo(_Magi2GenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": (
                "STRING",
                {
                    "multiline": True,
                    "default": "Animate the scene with gentle cinematic camera movement",
                },
            )
        }
        required.update(_generation_inputs())
        return {
            "required": required,
            "optional": {
                "api_key": ("STRING", {"multiline": False, "default": ""}),
                "image": ("IMAGE",),
                "resolution": _resolution_input(),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🌱 Magi 2"

    def run(
        self,
        prompt,
        aspect_ratio,
        duration,
        generate_audio,
        seed,
        api_key="",
        image=None,
        resolution="1080p",
    ):
        if image is None:
            raise ValueError("Connect one IMAGE to the Magi 2 Image-to-Video node.")
        key = _load_api_key(api_key)
        image_url = _upload_image(key, image)
        payload = {
            "prompt": (prompt or "").strip(),
            "image_url": image_url,
            **_generation_options(
                aspect_ratio,
                duration,
                generate_audio,
                seed,
                resolution,
            ),
        }
        return self._complete(
            key,
            _ENDPOINTS[self.PREFIX + "i2v"],
            payload,
            "Magi 2 I2V",
        )


class Magi2ReferenceToVideo(_Magi2GenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        video_choices = _list_input_files(VIDEO_EXTS)
        audio_choices = _list_input_files(AUDIO_EXTS)
        required = {
            "prompt": (
                "STRING",
                {
                    "multiline": True,
                    "default": "A dramatic cinematic scene matching the reference media",
                },
            )
        }
        required.update(_generation_inputs())
        optional = {
            "api_key": ("STRING", {"multiline": False, "default": ""}),
            "resolution": _resolution_input(),
        }
        for index in range(1, 11):
            optional[f"image_{index}"] = ("IMAGE",)
        for index in range(1, 6):
            optional[f"video_file_{index}"] = (
                video_choices,
                {
                    "default": _NONE_CHOICE,
                    "tooltip": "Select a file in ComfyUI/input, or use the URL/path field.",
                },
            )
            optional[f"video_url_{index}"] = (
                "STRING",
                {"multiline": False, "default": "", "tooltip": "URL or local path override."},
            )
        for index in range(1, 6):
            optional[f"audio_file_{index}"] = (
                audio_choices,
                {
                    "default": _NONE_CHOICE,
                    "tooltip": "Select a file in ComfyUI/input, or use the URL/path field.",
                },
            )
            optional[f"audio_url_{index}"] = (
                "STRING",
                {"multiline": False, "default": "", "tooltip": "URL or local path override."},
            )
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🌱 Magi 2"

    def run(
        self,
        prompt,
        aspect_ratio,
        duration,
        generate_audio,
        seed,
        api_key="",
        resolution="1080p",
        **kwargs,
    ):
        key = _load_api_key(api_key)

        images_list = []
        for index in range(1, 11):
            image = kwargs.get(f"image_{index}")
            if image is not None:
                print(f"[Magi 2 Reference] Uploading image {index}...")
                images_list.append(_upload_image(key, image))

        videos_list = []
        for index in range(1, 6):
            selected = kwargs.get(f"video_file_{index}", _NONE_CHOICE)
            override = kwargs.get(f"video_url_{index}", "")
            reference = selected if selected and selected != _NONE_CHOICE else override
            resolved = _resolve_media_ref(key, reference, "video")
            if resolved:
                videos_list.append(resolved)

        audios_list = []
        for index in range(1, 6):
            selected = kwargs.get(f"audio_file_{index}", _NONE_CHOICE)
            override = kwargs.get(f"audio_url_{index}", "")
            reference = selected if selected and selected != _NONE_CHOICE else override
            resolved = _resolve_media_ref(key, reference, "audio")
            if resolved:
                audios_list.append(resolved)

        payload = {
            "prompt": (prompt or "").strip(),
            **_generation_options(
                aspect_ratio,
                duration,
                generate_audio,
                seed,
                resolution,
            ),
        }
        if images_list:
            payload["images_list"] = images_list
        if videos_list:
            payload["videos_list"] = videos_list
        if audios_list:
            payload["audios_list"] = audios_list

        print(
            "[Magi 2 Reference] Submitting "
            f"({len(images_list)} image(s), {len(videos_list)} video(s), "
            f"{len(audios_list)} audio(s))..."
        )
        return self._complete(
            key,
            _ENDPOINTS[self.PREFIX + "ref"],
            payload,
            "Magi 2 Reference",
        )



class Magi2SpicyTextToVideo(Magi2TextToVideo):
    PREFIX = "spicy_"


class Magi2SpicyImageToVideo(Magi2ImageToVideo):
    PREFIX = "spicy_"


class Magi2SpicyReferenceToVideo(Magi2ReferenceToVideo):
    PREFIX = "spicy_"


NODE_CLASS_MAPPINGS = {
    "Magi2ApiKey": Magi2ApiKey,
    "Magi2TextToVideo": Magi2TextToVideo,
    "Magi2ImageToVideo": Magi2ImageToVideo,
    "Magi2ReferenceToVideo": Magi2ReferenceToVideo,
    "Magi2SpicyTextToVideo": Magi2SpicyTextToVideo,
    "Magi2SpicyImageToVideo": Magi2SpicyImageToVideo,
    "Magi2SpicyReferenceToVideo": Magi2SpicyReferenceToVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Magi2ApiKey": "🔑 Magi 2 API Key",
    "Magi2TextToVideo": "🌱 Magi 2 Text-to-Video",
    "Magi2ImageToVideo": "🌱 Magi 2 Image-to-Video",
    "Magi2ReferenceToVideo": "🌱 Magi 2 Reference-to-Video",
    "Magi2SpicyTextToVideo": "🌶️ Magi 2 Spicy Text-to-Video",
    "Magi2SpicyImageToVideo": "🌶️ Magi 2 Spicy Image-to-Video",
    "Magi2SpicyReferenceToVideo": "🌶️ Magi 2 Spicy Reference-to-Video",
}
