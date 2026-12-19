# Jenkins build of the training image

Job: http://jenkins.home.arpa:8081/job/llm-training-grounds/job/chatctm-train/

`Jenkinsfile` builds `docker/Dockerfile` from GitHub `main` on the Jenkins host (dgx-spark, arm64). It only builds the image.
It does not start training.

## Result
- `chatctm-train:<commit>` and `chatctm-train:latest`, in Docker on dgx-spark.
- The smoke test fails the build if the installed torch has no CUDA support. It does not test the GPU itself.

## Training data
The image holds code and jobs only. The large data and models stay on dgx-spark and are mounted when the container starts: see
`docker/README.md`.

## Changing the pipeline
The job holds its own copy of `Jenkinsfile`, so editing this file does not change the job. Paste the new version into the job's
Configure page. Once this folder is on GitHub `main`, switch the job to "Pipeline script from SCM" with the script path
`Jenkins/Jenkinsfile`.
