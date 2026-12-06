"""Modal Sandbox app for opt-mistral official reference-kit evaluation."""

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
APP_NAME = "opt-mistral-kit"
REPO_MOUNT = "/repo"
GIT_SETUP = (
    f"git config --global --add safe.directory {REPO_MOUNT} && cd {REPO_MOUNT} && git config core.fileMode false"
)


def build_image(repo: str) -> modal.Image:
    return (
        modal.Image.from_registry(IMAGE_TAG)
        .entrypoint([])
        .add_local_dir(
            repo,
            REPO_MOUNT,
            ignore=[".pytest_cache", ".hypothesis", "**/__pycache__", "**/*.pyc"],
        )
    )


def open_sandbox(image: modal.Image, gpu: str | None, vcpus: int, memory_gib: int, timeout: int):
    return modal.Sandbox.create(
        "sleep",
        "infinity",
        app=modal.App.lookup(APP_NAME, create_if_missing=True),
        image=image,
        gpu=gpu,
        cpu=vcpus,
        memory=(memory_gib * 512, memory_gib * 1024),
        timeout=timeout,
        workdir=REPO_MOUNT,
    )


def exec_out(sbx, cmd: str, timeout: int = 1200, env: dict | None = None, text: bool = True):
    proc = sbx.exec("bash", "-lc", cmd, timeout=timeout, env=env, text=text)
    out, err = proc.stdout.read(), proc.stderr.read()
    return out, err, proc.wait()
