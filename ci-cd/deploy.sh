#!/bin/bash
set -e
cd "$(dirname "$0")/.."

DEV_NS="dev"

kubectl create namespace ${DEV_NS} --dry-run=client -o yaml | kubectl apply -f -
sed -i "s|tag:.*|tag: \"${IMAGE_TAG}\"|g" helm/voice-pipeline-microservice/values.yaml
kubectl get deploy -n ${DEV_NS} || true
kubectl get pods -n ${DEV_NS} || true

echo "Cleaning up any failed pods..."

kubectl get pods -n ${DEV_NS} --field-selector=status.phase=Failed -o name | xargs -r kubectl delete -n ${DEV_NS}
kubectl get pods -n ${DEV_NS} --field-selector=status.phase=Unknown -o name | xargs -r kubectl delete -n ${DEV_NS}

# delete pending pod
kubectl get pods -n ${DEV_NS} --field-selector=status.phase=Pending -o name | xargs -r kubectl delete -n ${DEV_NS}

kubectl get rs -n ${DEV_NS} --no-headers -o custom-columns=NAME:.metadata.name,REPLICAS:.status.replicas | \
  awk '$2==0 {print $1}' | xargs -r -I {} kubectl delete rs {} -n ${DEV_NS}

sleep 5

helm upgrade --install voice-pipeline-microservice ./helm/voice-pipeline-microservice \
  --namespace ${DEV_NS} \
  --set image.repository=${DOCKER_REPO} \
  --set image.tag=${IMAGE_TAG} \
  --create-namespace \
  --wait \
  --timeout 150m \
  --debug || {
    echo "Helm deployment issues, checking details"
    kubectl get events -n ${DEV_NS} --sort-by='.lastTimestamp' | tail -20
    kubectl describe pods -n ${DEV_NS}
    exit 1
  }

# Resolve deployment name by label (safe if templates prefix release/chart)
DEPLOY_NAME=$(kubectl get deploy -n ${DEV_NS} -l app.kubernetes.io/name=voice-pipeline-microservice -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
if [ -n "$DEPLOY_NAME" ]; then
    echo "Waiting for rollout of deployment/$DEPLOY_NAME"
    kubectl rollout status deployment/${DEPLOY_NAME} -n ${DEV_NS} --timeout=900s || echo "Rollout not complete yet"
else
    echo "Deployment not found by label selector 'app.kubernetes.io/name=voice-pipeline-microservice'"
fi

kubectl get pods -n ${DEV_NS} -o wide
kubectl get svc -n ${DEV_NS}

# Resolve service name by label and check LB IP
SVC_NAME=$(kubectl get svc -n ${DEV_NS} -l app.kubernetes.io/name=voice-pipeline-microservice -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
if [ -n "$SVC_NAME" ]; then
    LB_IP=$(kubectl get svc ${SVC_NAME} -n ${DEV_NS} -o jsonpath='{.status.loadBalancer.ingress[0].ip}' 2>/dev/null || true)
    if [ -n "$LB_IP" ]; then
        echo "LoadBalancer External IP: http://${LB_IP}"
    else
        echo "LoadBalancer IP pending..."
        kubectl get svc ${SVC_NAME} -n ${DEV_NS}
    fi
else
    echo "Service not found by label selector 'app.kubernetes.io/name=voice-pipeline-microservice'"
fi

echo ""
echo "Deployment script finished!"





echo "Verifying Monitoring Setup..."


if kubectl get servicemonitor voice-pipeline-microservice -n ${DEV_NS} &> /dev/null; then
    echo "ServiceMonitor created successfully"
else
    echo "ServiceMonitor not found (may require Prometheus Operator)"
fi

# Check if PodMonitor was created
if kubectl get podmonitor voice-pipeline-microservice -n ${DEV_NS} &> /dev/null; then
    echo "PodMonitor created successfully"
else
    echo "PodMonitor not found (may require Prometheus Operator)"
fi

# Test metrics endpoint
POD_NAME=$(kubectl get pods -n ${DEV_NS} -l app.kubernetes.io/name=voice-pipeline-microservice -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")
if [ -n "$POD_NAME" ]; then
    echo ""
    echo "Testing metrics endpoint on pod: $POD_NAME"
    if kubectl exec -n ${DEV_NS} $POD_NAME -- curl -s http://localhost:8000/metrics | grep -q "voice_http_requests_total"; then
        echo "Metrics endpoint working!"
    else
        echo "Metrics endpoint may not be working properly"
    fi
else
    echo "No pod found to test metrics"
fi


