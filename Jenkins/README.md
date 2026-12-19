# Jenkins build of the training image

Job: http://jenkins.home.arpa:8081/job/llm-training-grounds/job/chatctm-train/

`Jenkinsfile` builds `docker/Dockerfile` from GitHub `main` on the Jenkins host (dgx-spark, arm64). It only builds the image.
It does not start training.

## Result
- `chatctm-train:<commit>` and `chatctm-train:latest`, in Docker on dgx-spark.
- The smoke test fails the build if the installed torch has no CUDA support. It does not test the GPU itself.

## Training data
`docker/app` is not in git. The job rebuilds it with `docker/make_context.py`, which needs the `data_*.pt` files and the
`pilot/*.pt` models. Those are not in git either, so the default build stops at "Prepare context" and lists what is missing.

Set `ALLOW_INCOMPLETE` to test the image build without them. That image is tagged `chatctm-train:<commit>-incomplete`, cannot
train, and does not change `latest`.

## Changing the pipeline
The job holds its own copy of `Jenkinsfile`, so editing this file does not change the job. Paste the new version into the job's
Configure page. Once this folder is on GitHub `main`, switch the job to "Pipeline script from SCM" with the script path
`Jenkins/Jenkinsfile`.
