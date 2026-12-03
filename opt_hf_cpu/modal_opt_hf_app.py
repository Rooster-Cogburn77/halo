"""The Modal app for the opt-hf kit run: Halo's public Hopper image with a committed checkout baked in. A Sandbox on that
image runs compare.py under the image's own interpreter, exactly as on a judge's node: 16 pinned CPUs, cold caches, two
discarded warm-ups and three measured launches a side for each row. No Modal function runs on the client's Python series
and no secret is attached to anything here.
"""
import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
APP_NAME = "opt-hf-kit"
REPO_MOUNT = "/repo"  # NOT /workspace: the image's own /workspace holds untracked leftovers (docker-examples/, license.txt,
# tutorials/) that git would record as a modified head; the kit runs from any tree it is cd'd into
# Uploads drop executable bits (AGENTS.md: "Files can lose their executable bit on the way"), which git would record as
# a modified head; file-mode changes are not content, so git is told to ignore them before anything reads the tree.
GIT_SETUP = f"git config --global --add safe.directory {REPO_MOUNT} && cd {REPO_MOUNT} && git config core.fileMode false"


def build_image(repo: str) -> modal.Image:
    """The Halo image plus the checkout at REPO_MOUNT, its .git included (the kit exports the base commit from it)."""
    return modal.Image.from_registry(IMAGE_TAG).entrypoint([]).add_local_dir(repo, REPO_MOUNT)


def open_sandbox(image: modal.Image, gpu: str | None, vcpus: int, memory_gib: int, timeout: int):
    """A sandbox kept alive by `sleep infinity`; every command is an exec under the image's own interpreter. Modal takes
    memory in MiB as (request, limit), so a 32 GiB ask is (16384, 32768)."""
    return modal.Sandbox.create(
        "sleep", "infinity", app=modal.App.lookup(APP_NAME, create_if_missing=True), image=image,
        gpu=gpu, cpu=vcpus, memory=(memory_gib * 512, memory_gib * 1024), timeout=timeout, workdir=REPO_MOUNT,
    )


def exec_out(sbx, cmd: str, timeout: int = 600, env: dict | None = None, text: bool = True):
    """`bash -lc cmd` in the sandbox -> (stdout, stderr, returncode); -1 means the exec hit its timeout."""
    process = sbx.exec("bash", "-lc", cmd, timeout=timeout, env=env, text=text)
    out, err = process.stdout.read(), process.stderr.read()
    return out, err, process.wait()
