# ChatCTM training in Docker

Everything the GPU laptop needed to train is in this folder: code, practice and test data (`app/run`, about 4 GB), the starting models
(`app/run/out`) and the three jobs that were waiting (`app/queue`): the general-practice round (z13a), its control (z13b) and a second round (z13c).
`python docker/make_context.py` (from the ChatCTM folder) rebuilds `app` after data or code changes.

## On the work computer
Needs: an NVIDIA GPU with a recent driver, and Docker with GPU support (Docker Desktop on Windows, or Docker + NVIDIA Container Toolkit on Linux).
Copy this whole `docker` folder there (USB drive or network), open a terminal in the folder above it, then:

    docker build -t chatctm-train docker
    docker run -d --gpus all --restart unless-stopped -v chatctm:/ctm --name chatctm chatctm-train

Check it sees the GPU:   docker exec chatctm nvidia-smi
Watch the runner:        docker logs -f chatctm
Watch a job:             docker exec chatctm tail -n 3 /ctm/logs/z13a_general.log
Fetch a trained model:   docker cp chatctm:/ctm/out/nGa1.pt .
Add a job:               docker cp job.json chatctm:/ctm/queue/
Stop / resume:           docker stop chatctm   /   docker start chatctm      (a stopped job resumes from its autosave)

## What has and has not been tested
Tested: every file job z13a needs is present (a short CPU run from this folder loads them all and trains).
Not tested: the image build, and the GPU kernels on this new GPU (they are compiled at start for whatever GPU is there).
