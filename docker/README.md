# ChatCTM training in Docker

The image holds the code and the four jobs a new container starts with: a plain round against more general practice, after
general practice, from two seeds (z18, z19). The practice data and starting models (about 4 GB) are not in git or in the image. They stay on the training computer,
and `docker-compose.yaml` mounts them.

| In the container | On dgx-spark | Change with | Holds |
|---|---|---|---|
| `/data` (read-only) | `/srv/timemachine-local/llm-training-grounds/chatctm-train` | `CTM_DATA` | `data_*.pt`, `pilot/*.pt` |
| `/ctm` | `/srv/timemachine-local/llm-training-grounds/output` | `CTM_OUT` | one folder per run, named `<date>-<hhmmss>` |

## Run it
Needs: an NVIDIA GPU with a recent driver, Docker with GPU support, and Python 3 on the host. From the ChatCTM folder:

    python3 docker/make_context.py
    docker compose build
    docker compose run --rm chatctm python /app/runner.py --check

The check trains nothing. It reports missing or empty files, whether the GPU is visible, and whether the GPU kernels compile. Run the first command again after
changing code or jobs.

Start training (the three jobs run one after another, each with a 150 minute training budget, on the GPU):

    docker compose up -d

Watch the runner:        docker compose logs -f
Watch a job:             tail -n 3 /srv/timemachine-local/llm-training-grounds/output/<run>/logs/z13a_general.log
Trained models:          /srv/timemachine-local/llm-training-grounds/output/<run>/out/
Add a job:               copy a job .json into /srv/timemachine-local/llm-training-grounds/output/<run>/queue/
Stop / resume:           docker compose stop   /   docker compose start      (a stopped job resumes from its autosave)

Each new container starts a new run with fresh copies of the starting models and jobs. Stopping and starting a container continues
its run. To continue an older run in a new container: `CTM_RUN=<folder name> docker compose up -d`.

## What has and has not been tested
Tested: the runner's file handling (`python docker/test_runner.py`), and on dgx-spark the image build and compiling the GPU kernels.
Not tested: a complete training run on dgx-spark.
