#!/bin/bash
set -e
cd "$(dirname "$0")/.."


export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1



if docker image inspect ${DOCKER_REPO}:latest > /dev/null 2>&1; then
    echo "Found cached image locally. Using for build cache."
    CACHE_FROM="--cache-from ${DOCKER_REPO}:latest"
else
    echo "No local cache found. Trying to pull from registry..."
    if docker pull ${DOCKER_REPO}:latest 2>/dev/null; then
        echo "Pulled cached image from registry."
        CACHE_FROM="--cache-from ${DOCKER_REPO}:latest"
    else
        echo "No cached image available. Building from scratch."
        CACHE_FROM=""
    fi
fi


docker build \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    ${CACHE_FROM} \
    --label "build.number=${BUILD_NUMBER:-unknown}" \
    --label "git.commit=${GIT_COMMIT:-unknown}" \
    --label "git.branch=${GIT_BRANCH:-unknown}" \
    -t ${DOCKER_REPO}:${IMAGE_TAG} \
    -t ${DOCKER_REPO}:latest \
    .

IMAGE_SIZE=$(docker images ${DOCKER_REPO}:${IMAGE_TAG} --format "{{.Size}}")
echo " Image size: ${IMAGE_SIZE}"


docker push ${DOCKER_REPO}:${IMAGE_TAG}
docker push ${DOCKER_REPO}:latest
echo "Image pushed successfully!"
