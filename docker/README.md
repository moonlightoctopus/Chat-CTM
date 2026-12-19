# ChatCTM training in Docker

The image holds the code and the three jobs that were waiting: the general-practice round (z13a), its control (z13b) and a second
round (z13c). The practice data and starting models (about 4 GB) are not in git or in the image. They stay on the training computer,
and `docker-compose.yaml` mounts them.

| In the container | On dgx-spark | Change with | Holds |
|---|---|---|---|
| `/data` (read-only) | `/srv/timemachine-local/llm-training-grounds/chatctm-train` | `CTM_DATA` | `data_*.pt`, `pilot/*.pt` |
| `/ctm` | `/srv/timemachine-local/llm-training-grounds/output` | `CTM_OUT` | `queue`, `done`, `failed`, `logs`, `out` (trained models) |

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
Watch a job:             tail -n 3 /srv/timemachine-local/llm-training-grounds/output/logs/z13a_general.log
Trained models:          /srv/timemachine-local/llm-training-grounds/output/out/
Add a job:               copy a job .json into /srv/timemachine-local/llm-training-grounds/output/queue/
Stop / resume:           docker compose stop   /   docker compose start      (a stopped job resumes from its autosave)

The starting models and jobs are copied into `/ctm` on the first start only. Delete `.seeded` there to copy them again: this
replaces same-named models in `out/`.

## What has and has not been tested
Tested: the runner's file handling (`python docker/test_runner.py`).
Not tested: the full image build with torch, and the GPU kernels on this GPU (they are compiled at start for whatever GPU is there).
