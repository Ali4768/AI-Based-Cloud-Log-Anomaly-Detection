# AI-Based Cloud Log Anomaly Detection

[![Tests](https://github.com/Ali4768/AI-Based-Cloud-Log-Anomaly-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Ali4768/AI-Based-Cloud-Log-Anomaly-Detection/actions/workflows/ci.yml)

Finds failures in cloud systems by looking for unusual patterns in server logs. It compares a keyword rule, a machine learning model (Isolation Forest) and a deep learning model (LSTM), then serves the better trained model as a small API.

## The problem

Cloud systems write far more log lines than people can read. Searching for words like "error" is easy, but it misses failures where every single line looks normal and only the order, or a missing step, is wrong. This project tests whether a model that learns normal behaviour can find those failures too.

## How it works

```mermaid
flowchart LR
    A[Raw HDFS logs] --> B[Group lines by block ID]
    B --> C[Drain3: line to event number]
    C --> D[Isolation Forest: event counts]
    C --> E[LSTM: event order]
    B --> K[Keyword baseline]
    D --> F[Threshold from validation data]
    E --> F
    K --> F
    F --> G[Test on newest 20% of blocks]
    F --> H[FastAPI service in Docker]
```

## Data

Both datasets come from [LogHub](https://github.com/logpai/loghub).

| Dataset | Log lines | Cases | Normal | Abnormal |
|---|---|---|---|---|
| OpenStack | 207,820 | 2,069 VMs | 2,065 | **4** |
| HDFS, full | 11,175,629 | 575,061 blocks | 558,223 | 16,838 |
| HDFS, 10% sample used here | 1,117,382 | 57,447 blocks | 55,821 | 1,626 |

**Why not OpenStack?** I started with OpenStack, but it has only 4 abnormal VMs. One right or wrong answer would change recall by 25 points, so a fair test is not possible. All 4 also have 28 log lines, the same as a typical normal VM. I kept the OpenStack exploration and used HDFS for the models.

The sample picks whole blocks by a hash of the block ID. It does not look at the labels, so the share of failures stays natural.

## Method

1. **Parsing.** Block IDs, IP addresses, paths and numbers are masked. Drain3 then groups similar lines into templates (18 were found).
2. **Keyword baseline.** Counts lines with a warning level or the words error, exception or fail.
3. **Isolation Forest.** Uses how many times each event happens in a block.
4. **LSTM.** A small next-event model with 27,222 parameters. The score is the most surprising event in the block, including an unexpected ending.

**How data leakage is avoided**

- Blocks are split by time: oldest 60% for training, next 20% for validation, newest 20% for testing.
- Drain3 and both models learn from normal training blocks only.
- Thresholds and the best model are chosen on validation data. The test data was not used to tune anything.

## Results

Test data: 11,490 blocks, 145 of them abnormal.

| Model | Precision | Recall | F1 | F1 95% range | Average precision | Response time (median / p95) |
|---|---|---|---|---|---|---|
| Keyword baseline | 1.000 | 0.593 | 0.745 | 0.677 to 0.804 | 0.598 | 0.15 / 0.22 ms |
| Isolation Forest | 0.115 | 0.228 | 0.153 | 0.108 to 0.203 | 0.043 | 9.19 / 9.68 ms |
| LSTM | 0.575 | 1.000 | 0.731 | 0.683 to 0.776 | 0.918 | 0.44 / 0.52 ms |

Response time is for one block, from raw log lines to decision, on one CPU thread of a GitHub Actions Linux machine. It does not include network time. All numbers come from [`reports/results.json`](reports/results.json).

![Confusion matrices](reports/figures/04_confusion_matrices.png)

![Precision and recall](reports/figures/05_precision_recall.png)

**What this means**

- **The LSTM is the better trained model.** It found all 145 failures, and the Isolation Forest found 33.
- **The LSTM did not beat the simple baseline on F1.** The two scores are very close and their ranges overlap. The baseline gave no false alarms but missed 59 failures. The LSTM missed none but gave 107 false alarms.
- **The LSTM ranks blocks better.** Its average precision is 0.918 against 0.598, so the model separates the classes well, but the threshold did not carry over perfectly to newer data. Its F1 was 0.924 on validation and 0.731 on test.
- **The system changed over time.** Failures fell from 3.6% of blocks in validation to 1.3% in test. The Isolation Forest suffered most: its F1 fell from 0.703 to 0.153.
- **Half of the LSTM's false alarms were harmless.** 53 of the 107 contain normal but rare events where HDFS copies a block to another machine.

## Limitations

- HDFS is one storage system from 2008. The results may not carry over to other cloud systems, or to OpenStack.
- Only a 10% sample was used, with one random seed and no wide search for better settings.
- Labels are needed to pick normal training blocks and to choose thresholds. A real system may not have them.
- 97.5% of normal test blocks have an event sequence that was already seen in training. HDFS is repetitive, so it is easier than many real logs.
- The API needs all the lines of a finished block. A block that is still being written can look abnormal because its ending is missing.
- The API has no login or rate limit, so it should not be put on the public internet as it is.

## Run it

You need Python 3.11 or newer, about 1 GB of free disk space and an internet connection.

```bash
git clone https://github.com/Ali4768/AI-Based-Cloud-Log-Anomaly-Detection.git
cd AI-Based-Cloud-Log-Anomaly-Detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run_all.sh
```

This runs the tests, downloads the data (about 190 MB), trains the models and writes the results to `reports/`. Small differences from the table are normal on another computer.

**Start the API** (trained models are included in the repo):

```bash
uvicorn src.service:app --port 8000
```

In a second terminal:

```bash
curl -H "Content-Type: application/json" -d @examples/request.json http://localhost:8000/predict
```

The example holds one normal and one abnormal block. Interactive API pages are at http://localhost:8000/docs.

**Or use Docker:**

```bash
docker build -t log-anomaly .
docker run -p 8000:8000 log-anomaly
```

## Project structure

| Path | Purpose |
|---|---|
| `src/download_data.py` | Download the datasets and check them |
| `src/explore_openstack.py` | Count OpenStack cases and draw charts |
| `src/prepare_hdfs.py` | Take the 10% HDFS sample |
| `src/parsing.py` | Group lines by block and turn them into events |
| `src/models.py` | Baseline, Isolation Forest and LSTM |
| `src/train.py`, `src/evaluate.py` | Train, compare and draw results |
| `src/detector.py`, `src/service.py` | Load the best model and serve the API |
| `tests/` | Automated tests |
| `.github/workflows/` | Tests, Docker check and the full experiment |

## Future work

- Update the threshold as the system changes over time.
- Combine the keyword rule and the LSTM to reduce false alarms.
- Repeat with several random seeds and the full HDFS dataset.
- Test on another system, for example BGL, or OpenStack with more injected failures.

## Data source

Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics.* ISSRE, 2023. Data: [Zenodo](https://zenodo.org/records/8196385).
