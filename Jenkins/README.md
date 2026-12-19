# Jenkins build of the training image

Job: http://jenkins.home.arpa:8081/job/llm-training-grounds/job/chatctm-train/

`Jenkinsfile` builds `docker/Dockerfile` from GitHub `main` on the Jenkins host (dgx-spark, arm64). It then
checks the data files, the GPU and the GPU kernels, which trains nothing.

Tick `START_TRAINING` to also start the queued training jobs in the `chatctm` container. Every start is a new run of all jobs,
with its own dated results folder. If that container is working on a job, the build fails and leaves it alone. The build also fails if training fails within three minutes. Results, logs and stopping: see `docker/README.md`.

## Result
- `chatctm-train:<commit>` and `chatctm-train:latest`, in Docker on dgx-spark.
- The smoke test fails the build if the installed torch has no CUDA support. The data and GPU check runs after it.

## Training data
The image holds code and jobs only. The large data and models stay on dgx-spark and are mounted when the container starts: see
`docker/README.md`.

## Changing the pipeline
The job reads `Jenkins/Jenkinsfile` from GitHub `main`: push a change there and the next build uses it.
