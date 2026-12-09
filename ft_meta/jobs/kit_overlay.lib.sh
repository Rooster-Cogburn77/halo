#!/usr/bin/env bash
# ft-meta TRAIN jobs: run the CLONE's kit source, not the image's own /workspace.
#
# Why (Dec 6, design §22 — verified from the image itself): public.ecr.aws/whitecircle/halo:hopper-1.3.0
# carries the kit at v1.3.0 @ 14a6ce319 (label org.opencontainers.image.revision; built
# 2026-12-01T00:51:37Z; manifest sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5).
# /workspace/jinja-templates there has NO muse-glimmer dir and /workspace/halo has 0 muse_glimmer
# references: Muse Glimmer support and the pinned chat template landed 2026-12-02 (dbfe106a,
# 21bab7db), after the image. The lane's config, recipe and template were verified at the clone's
# commit. uv.lock and pyproject.toml are byte-identical v1.3.0..<clone>, so the clone's UNMODIFIED
# source runs on the image's own dependency pins with nothing installed — the shape
# `whitehalo launch` uses when it mounts a checkout at /workspace.
#
# Sourced by jobs/sft.sh and jobs/stage3.sh. Staged source (read-only bucket mount):
#   $KIT_SRC/KIT_COMMIT.txt      the commit the lane verified (full sha)
#   $KIT_MANIFEST = $KIT_SRC/KIT_MANIFEST.sha256   sha256sum -c lines for every staged file
#   halo/ scripts/training/ jinja-templates/ pyproject.toml   (pipeline/stage_kit.py builds it)
# kit_overlay copies it to container NVMe ($KIT), verifies commit + manifest + the template pin, and
# PROVES the clone is live (cwd + PYTHONPATH win over the image's editable /workspace install). On
# success it exports PYTHONPATH="$KIT"; callers then `cd "$KIT"` so a yaml's CWD-relative
# chat_template resolves inside the kit.
#
# kit_modified stays false: these are the repository's own bytes at the recorded commit.
#
# Return codes (fail-fast, before any model download):
#   3  missing prereq / staged commit is not the verified one / manifest mismatch / template pin mismatch
#   1  the live-import proof failed

KIT_SRC="${KIT_SRC:-/outputs/ft_meta/kit}"
KIT="${KIT:-/tmp/kit}"
KIT_TEMPLATE_REL="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

kit_overlay() {
  local pinned="$1"    # bucket copy of the pinned template
  local want_sha="$2"  # sha256 the kit's template, that copy and the lane must all share
  local f
  for f in "$KIT_SRC/KIT_MANIFEST.sha256" "$KIT_SRC/KIT_COMMIT.txt" "$pinned"; do
    if [ ! -f "$f" ]; then
      echo "MISSING kit-overlay prereq: $f" >&2
      return 3
    fi
  done
  if [ -z "${KIT_COMMIT:-}" ]; then
    echo "kit_overlay: KIT_COMMIT must name the commit the lane verified" >&2
    return 3
  fi
  local got_commit
  got_commit="$(tr -d '[:space:]' < "$KIT_SRC/KIT_COMMIT.txt")"
  if [ "$got_commit" != "$KIT_COMMIT" ]; then
    echo "KIT COMMIT MISMATCH: staged '$got_commit', lane verified '$KIT_COMMIT'" >&2
    return 3
  fi
  case "$KIT" in
    /tmp/*) ;;
    *)
      echo "kit_overlay: refusing to replace KIT='$KIT' (must be under /tmp)" >&2
      return 3
      ;;
  esac
  rm -rf "$KIT"
  mkdir -p "$KIT"
  if ! cp -r "$KIT_SRC"/. "$KIT"/; then
    echo "KIT COPY FAILED from $KIT_SRC" >&2
    return 3
  fi
  chmod -R u+w "$KIT"
  if ! (cd "$KIT" && sha256sum --quiet -c KIT_MANIFEST.sha256); then
    echo "KIT MANIFEST MISMATCH: staged source differs from KIT_MANIFEST.sha256" >&2
    return 3
  fi
  local kit_sha pin_sha
  kit_sha="$(sha256sum "$KIT/$KIT_TEMPLATE_REL" | cut -d' ' -f1)"
  pin_sha="$(sha256sum "$pinned" | cut -d' ' -f1)"
  if [ "$kit_sha" != "$want_sha" ] || [ "$pin_sha" != "$want_sha" ]; then
    echo "TEMPLATE PIN MISMATCH: kit=$kit_sha pinned=$pin_sha expected=$want_sha" >&2
    return 3
  fi
  local proof
  if ! proof="$(cd "$KIT" && PYTHONPATH="$KIT" python -c 'import json, os, sys, halo, transformers, trl, peft
kit = os.path.realpath(sys.argv[1])
live = os.path.realpath(halo.__file__)
print(json.dumps({"halo": live, "under_kit": live.startswith(kit + os.sep), "transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__}))
sys.exit(0 if live.startswith(kit + os.sep) else 1)' "$KIT")"; then
    echo "KIT NOT LIVE: import halo did not resolve under $KIT ($proof)" >&2
    return 1
  fi
  export PYTHONPATH="$KIT"
  echo "KIT_OVERLAY_OK: commit=$KIT_COMMIT src=$KIT_SRC live=$KIT $proof"
  return 0
}
