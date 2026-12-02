"""Download the pinned 8-bit checkpoint using macOS certificate trust."""

import ssl

import httpx
from huggingface_hub import set_client_factory, snapshot_download
from pip._vendor import truststore


def main():
    """Download the checkpoint to the existing local Hugging Face cache."""
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    set_client_factory(lambda: httpx.Client(verify=context, follow_redirects=True))
    path = snapshot_download(
        repo_id="mlx-community/gemma-4-12B-it-8bit",
        revision="200bb6db075e137a4deb08838865ac4ddb86292e",
        cache_dir="data/local/hub",
    )
    print(path)


if __name__ == "__main__":
    main()
