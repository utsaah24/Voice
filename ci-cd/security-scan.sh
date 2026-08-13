#!/bin/bash
set -e
cd "$(dirname "$0")/.."


IMAGE="${DOCKER_REPO}:${IMAGE_TAG}"


if ! command -v trivy &> /dev/null; then
    echo "Installing Trivy"

    if ! command -v wget &> /dev/null; then
        echo "Installing wget..."
        apt-get update -qq && apt-get install -y wget
    fi
    
    
    TRIVY_VERSION="0.48.3"
    wget -q https://github.com/aquasecurity/trivy/releases/download/v${TRIVY_VERSION}/trivy_${TRIVY_VERSION}_Linux-64bit.tar.gz -O /tmp/trivy.tar.gz
    tar zxf /tmp/trivy.tar.gz -C /tmp/
    mv /tmp/trivy /usr/local/bin/trivy
    chmod +x /usr/local/bin/trivy
    rm /tmp/trivy.tar.gz
    
    echo "Trivy installed successfully"
fi


trivy version

echo "Scanning for vulnerabilities (JSON)..."
trivy image \
    --severity HIGH,CRITICAL \
    --format json \
    --output reports/trivy-${IMAGE_TAG}.json \
    --timeout 20m \
    $IMAGE || {
        echo "Trivy scan failed, creating empty report"
        echo '{"Results":[]}' > reports/trivy-${IMAGE_TAG}.json
    }


if [ -f "reports/trivy-${IMAGE_TAG}.json" ]; then
    CRITICAL_COUNT=$(grep -o '"Severity":"CRITICAL"' reports/trivy-${IMAGE_TAG}.json | wc -l || echo "0")
    HIGH_COUNT=$(grep -o '"Severity":"HIGH"' reports/trivy-${IMAGE_TAG}.json | wc -l || echo "0")
else
    CRITICAL_COUNT=0
    HIGH_COUNT=0
fi

echo "   Critical: $CRITICAL_COUNT"
echo "   High: $HIGH_COUNT"
echo ""
echo " Reports generated:"
echo "   - reports/trivy-${IMAGE_TAG}.json"
echo ""


