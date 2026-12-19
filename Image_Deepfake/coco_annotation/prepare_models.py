"""Download the pinned generator snapshots into this checkout for offline inference."""
import argparse
import json
import os

from generate_coco_local import MODELS, REVISIONS, ROOT, local_model, save_atomically


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))
    from huggingface_hub import snapshot_download

    for model in dict.fromkeys(args.models):
        try:
            path = local_model(model)
        except ValueError:
            repo, _ = MODELS[model]
            directory = ROOT / "models" / model
            snapshot_download(repo_id=repo, revision=REVISIONS[model], local_dir=directory)
            metadata = {"repo": repo, "revision": REVISIONS[model]}
            save_atomically(directory / "local_snapshot.json",
                            lambda stream: stream.write(json.dumps(metadata, indent=2).encode() + b"\n"))
            path = local_model(model)
        print(f"{model}: {path}")


if __name__ == "__main__":
    main()
