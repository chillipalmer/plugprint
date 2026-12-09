#!/bin/sh
# Configure this clone: project identity and privacy hooks.
# The global git identity is never used for this repository.
set -e
cd "$(git rev-parse --show-toplevel)"
git config --local user.name "plugprint-dev"
git config --local user.email "plugprint-dev@users.invalid"
git config --local user.useConfigOnly true
git config --local core.hooksPath tools/hooks
echo "Repository identity and hooks configured."
