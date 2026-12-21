"""Load the published VLX-Decide model and its trained decision heads."""

import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file

from .inference import Decider


class VLXDecide(Decider):
    @classmethod
    def from_pretrained(cls, model, *, revision=None, device="cuda:0", batch_size=1, verify="full",
                        local_files_only=False, attn_implementation=None):
        root = Path(model).expanduser()
        if not root.is_dir():
            from huggingface_hub import snapshot_download

            root = Path(snapshot_download(str(model), revision=revision, local_files_only=local_files_only))
        manifest = json.loads((root / "MODEL_MANIFEST.json").read_text())
        if verify not in {"full", "size"}:
            raise ValueError("verify must be 'full' or 'size'")
        for name, size in manifest["files_bytes"].items():
            asset = root / name
            if asset.stat().st_size != size:
                raise ValueError(f"Size mismatch: {name}")
            if verify == "full" or name == "pointer.safetensors":
                with asset.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if digest != manifest["files_sha256"][name]:
                    raise ValueError(f"SHA-256 mismatch: {name}")

        instance = cls(str(root), device=device, batch_size=batch_size,
                       attn_implementation=attn_implementation)
        if instance.model.arch != "pointer" or instance.model.pointer_pool != "last" or not instance.model.uses_spans:
            raise ValueError("The published last-token Pointer model did not load")
        exported = load_file(str(root / "pointer.safetensors"))
        loaded = instance.model.pointer.state_dict()
        if loaded.keys() != exported.keys() or any(
            not tensor.detach().cpu().equal(exported[name].float()) for name, tensor in loaded.items()
        ):
            raise ValueError("Loaded Pointer tensors differ from the published weights")
        return instance
