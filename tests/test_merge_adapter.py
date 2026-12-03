import json
from types import SimpleNamespace

import pytest
import yaml

from src.merge_adapter import main, merged_repo_id, push_merged

CFG = yaml.safe_load(open("configs/sft.yaml"))


def test_merged_repo_id_names_the_dtype():
    assert merged_repo_id(CFG, "sft-150k-lr2e-4", "me", "bfloat16") == "me/tiny-gambits-sft-150k-lr2e-4-merged-bf16"
    assert merged_repo_id(CFG, "sft-150k-lr2e-4", "me", "float16") == "me/tiny-gambits-sft-150k-lr2e-4-merged-fp16"
    with pytest.raises(ValueError):
        merged_repo_id(CFG, "sft-150k-lr2e-4", "me", "float32")


class _FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, private, exist_ok):
        self.calls.append(("create_repo", repo_id, private, exist_ok))

    def upload_folder(self, repo_id, folder_path, commit_message):
        self.calls.append(("upload_folder", repo_id, sorted(p.name for p in __import__("pathlib").Path(folder_path).iterdir())))
        return SimpleNamespace(oid="abc123")


def test_push_merged_writes_merge_info_and_uploads_privately(tmp_path):
    (tmp_path / "model.safetensors").write_text("w")
    api = _FakeApi()
    info = {"adapter_repo": "me/a", "base_model": "Qwen/Qwen2.5-3B-Instruct", "dtype": "bfloat16"}
    assert push_merged(str(tmp_path), "me/m", info, private=True, api=api) == "abc123"
    assert json.loads((tmp_path / "merge_info.json").read_text()) == info
    assert api.calls[0] == ("create_repo", "me/m", True, True)
    assert api.calls[1] == ("upload_folder", "me/m", ["merge_info.json", "model.safetensors"])


def test_push_requires_an_explicit_16bit_dtype():
    with pytest.raises(SystemExit):
        main(["--run-name", "sft-150k-lr2e-4", "--out", "/tmp/x", "--push"])
    with pytest.raises(SystemExit):
        main(["--run-name", "sft-150k-lr2e-4", "--out", "/tmp/x", "--push", "--dtype", "float32"])
