#!/usr/bin/env bash
# Initialize the pinned simulator checkout.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
git -C "$repo" submodule update --init third_party/libero_perm
[[ $(git -C "$repo/third_party/libero_perm" rev-parse HEAD) == 712c808f4836046fb63df190a49f4cc00d09b9ec ]]
echo "Combined inference sources ready: $repo"
