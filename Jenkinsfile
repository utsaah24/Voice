pipeline {
    agent any

    
    environment {
    DOCKER_REPO = "voiceracxai/voice-pipeline-microservice"
    IMAGE_TAG = "${env.BUILD_NUMBER}"
    DOCKER_CREDENTIALS_ID = 'dockerhub-creds'
    ACK_CREDENTIALS_ID = 'ack-config'

    PATH = "/usr/local/bin:$PATH"
    PIP_CACHE_DIR = "${env.WORKSPACE}/.pip-cache"
    VENV_DIR = "${env.WORKSPACE}/.venv"
    
    QA_EMAIL = "Shradhesh@voiceracx.ai"
    MANAGER_EMAIL = "Mohit@voiceracx.ai"
    DEV_EMAIL = "Shradhesh@voiceracx.ai"
    }


    options {
        buildDiscarder(logRotator(numToKeepStr: '10')) //last 10 builds only 
        disableConcurrentBuilds() // no parallel builds
        timeout(time: 500, unit: 'MINUTES') // max wait for user input
    }

    stages {

        stage('Checkout') {
            steps {
                checkout scm
                script {
                    env.GIT_COMMIT_MSG = sh(
                        script: 'git log -1 --pretty=%B',
                        returnStdout: true
                    ).trim()
                    env.GIT_AUTHOR = sh(
                        script: 'git log -1 --pretty=%an',
                        returnStdout: true
                    ).trim()
                    env.GIT_BRANCH = sh(
                        script: 'git rev-parse --abbrev-ref HEAD',
                        returnStdout: true
                    ).trim()
                }

                echo "Branch: ${env.GIT_BRANCH}"
                echo "Commit: ${env.GIT_COMMIT_MSG}"
                echo "Author: ${env.GIT_AUTHOR}"
            }
        }
        

        stage('Setup Environment') {
    steps {
        script {

            def startTime = System.currentTimeMillis()
            
            sh '''
                echo "---------------------------Setting up Python environment---------------"

                # Create necessary directories
                mkdir -p ${PIP_CACHE_DIR}
                mkdir -p reports

                # Calculate hash of current requirements.txt
                REQ_HASH=$(md5sum requirements.txt | awk '{print $1}')
                CACHE_FILE="${VENV_DIR}/.req_hash"

                # Create venv if missing
                if [ ! -d "${VENV_DIR}" ]; then
                    echo "Virtual environment not found — creating..."
                    python3 -m venv ${VENV_DIR}
                fi

                # Activate venv
                . ${VENV_DIR}/bin/activate

                # Upgrade pip, setuptools, wheel quietly
                echo "Upgrading pip and essentials..."
                pip install --quiet --cache-dir ${PIP_CACHE_DIR} --upgrade pip setuptools wheel

                # Determine whether requirements changed
                if [ -f "$CACHE_FILE" ]; then
                    CACHED_HASH=$(cat $CACHE_FILE)
                else
                    CACHED_HASH=""
                fi

                if [ "$REQ_HASH" != "$CACHED_HASH" ]; then
                    echo "Requirements changed or not cached — installing/updating packages..."
                    pip install \
                        --cache-dir ${PIP_CACHE_DIR} \
                        --no-warn-script-location \
                        --disable-pip-version-check \
                        -r requirements.txt
                    echo "$REQ_HASH" > $CACHE_FILE
                else
                    echo "Requirements unchanged — skipping reinstall."
                fi

                echo "Environment setup complete!"

                df -h /
            '''
            
            def duration = (System.currentTimeMillis() - startTime) / 1000
            echo "Setup took ${duration} seconds"
        }
    }
}
     
        
        stage('Pre-Build Clean Up'){
            steps {
                sh '''
                  echo "-----------------------Pre_build_clean_up ----------------------"
                  echo "disk space => "
                  df -h /

                  # jenkins have mounted to host docker daemon which need intermediate container for communication
                  echo "Stopping and removing stopped containers..."
                  docker container prune -f || true

                  docker pull ${DOCKER_REPO}:latest || true
                  echo "Latest cache image"
                  KEEP_ID=$(docker images --format '{{.Repository}}:{{.Tag}} {{.ID}}' \
                        | grep "${DOCKER_REPO}:latest" | awk '{print $2}' | tail -1)
                  
                  if [ -n "$KEEP_ID" ]; then
                        echo "Found cached image ID: $KEEP_ID"
                        echo "Removing all other images except cached one"
                        docker image ls -q | grep -v "$KEEP_ID" | xargs -r docker rmi -f || true
                  else
                        echo "No cached image found locally. Cleaning all images"
                        docker image prune -af || true
                  fi

                  docker system prune -af || true

                '''
            }
        }

        stage('Docker Login, Build, Push to registry') {
            steps {
                withCredentials([string(credentialsId: "${DOCKER_CREDENTIALS_ID}", variable: 'DOCKER_PAT')]) {
                    sh '''
                    
                    echo $DOCKER_PAT | docker login -u vocieracx --password-stdin
                    chmod +x ci-cd/build.sh
                    ./ci-cd/build.sh
                    
                    '''
                }
            }
        }


    stage(' Security Scan') {
        steps {
        sh 'chmod +x ci-cd/security-scan.sh'
        sh './ci-cd/security-scan.sh || true'
        }
    post {
        always {
            // Archives trivy-123.json, trivy-123.txt, etc.
            archiveArtifacts artifacts: 'reports/trivy-*.*', allowEmptyArchive: true
        }
    }
    }


    stage('Deploy to ACK') {
        when {
        expression { 
            env.GIT_BRANCH == 'pipecat-as-microservice' || 
            env.BRANCH_NAME == 'pipecat-as-microservice' ||
            env.GIT_BRANCH.contains('pipecat-as-microservice')
        }
        }
        environment {
            ENVIRONMENT = 'dev'
            PRODUCTION_NS = 'dev'
        }
    steps {

        // input message: ' Deploy to PRODUCTION?', 
        //       ok: 'Deploy Now',
        //       submitter: 'admin,devops'

    script{      
        withCredentials([file(
            credentialsId: 'ack-config',
            variable: 'KUBECONFIG_FILE'
        )]) {


            sh '''
                #!/bin/bash
                set -x
                export KUBECONFIG=$KUBECONFIG_FILE
                export PATH=$PATH:/usr/local/bin

                echo "Verifying cluster access..."
                kubectl cluster-info || echo "Cluster info failed"
                kubectl get nodes || echo "Get nodes failed"


                # Install Helm if missing
                if ! command -v helm &> /dev/null; then
                    echo "Helm not found. Installing..."
                    curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash || {
                     echo "Helm installation failed, but continuing with existing version if available..."
                    }
                else
                    echo "Helm already installed at $(which helm)"
                fi
               
                helm version
                chmod +x ci-cd/deploy.sh
                bash  ci-cd/deploy.sh
            '''
        }
    }
    }
}
    
    }

    post {
        always {
            echo "Pipeline finished. Image: ${DOCKER_REPO}:${IMAGE_TAG}"
        }
        success {
            echo "Deployment successful!"
        }
        failure {
            echo "Pipeline failed. Check logs above."
        }
    }
}
