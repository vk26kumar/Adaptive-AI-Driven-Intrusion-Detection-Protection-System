# A-IDAPS-FL: Adaptive AI-Driven Intrusion Detection and Protection System with Federated Learning

B.Tech Major Project, Group G-52, Department of Computer Science and Engineering (Machine Learning and Cyber Security), Madan Mohan Malaviya University of Technology (MMMUT), Gorakhpur.

A-IDAPS-FL watches network traffic, detects attacks with a hybrid AI model, explains each decision in plain language, and can block the attacking address in the firewall. The AI model is trained with **federated learning**: several sites train together without any site sharing its raw traffic.

| Result (CIC-IDS2017, 283,074 unseen test flows) | Value |
|---|---|
| Accuracy | 99.28% |
| Attacks detected (recall) | 99.94% |
| Normal traffic wrongly flagged (false positive rate) | 0.88% |
| Raw traffic records sent to the server during training | 0 |

---

## Contents

1. [What the system does](#1-what-the-system-does)
2. [How it works](#2-how-it-works)
3. [Repository structure](#3-repository-structure)
4. [Quick start: run the dashboard](#4-quick-start-run-the-dashboard)
5. [Using the dashboard](#5-using-the-dashboard)
6. [Other ways to run it](#6-other-ways-to-run-it)
7. [Reproducing the research results](#7-reproducing-the-research-results)
8. [Results](#8-results)
9. [Configuration](#9-configuration)
10. [Limitations](#10-limitations)
11. [Troubleshooting](#11-troubleshooting)
12. [Dataset, references and license](#12-dataset-references-and-license)

---

## 1. What the system does

| Capability | Description |
|---|---|
| Detect | Every network connection is turned into 30 traffic features and scored by two AI models. A connection is called an attack if either model is confident. |
| Explain | Each alert shows the main reasons in plain words, computed with SHAP (for the classifier) and the per-feature reconstruction error (for the anomaly detector). |
| Protect | If the same outside address causes 3 strong alerts within 60 seconds, it can be blocked in Windows Firewall or iptables. Practice mode (records only) is the default; every block can be undone. |
| Learn privately | The model is trained across 4 simulated organisations with the Flower framework over TLS. Only model weights travel; raw traffic never leaves a site. |
| Adapt locally | A computer can join as an extra site and teach the model what its own normal traffic looks like, again without sharing that traffic. |

---

## 2. How it works

![System architecture](assets/architecture.png)

### 2.1 Federated training

The CIC-IDS2017 dataset is split across four nodes so that each node sees different attack types, as real organisations would (non-IID data):

| Node | Attack types it sees | Flows | Attack flows |
|---|---|---|---|
| 0 | DDoS, DoS | 668,245 | 304,550 |
| 1 | PortScan, Bot | 492,412 | 128,717 |
| 2 | BruteForce, WebAttack | 376,508 | 12,812 |
| 3 | almost only normal traffic | 727,429 | 38 |

1. Each node trains locally on its own data.
2. The **Autoencoder** is combined with Federated Averaging (FedAvg), 15 rounds.
3. The **XGBoost** classifier is combined by tree bagging (each node adds new trees to a shared model), 40 rounds.
4. The server calibrates the decision thresholds on its own labelled calibration data and applies Platt scaling so that the scores are real probabilities.
5. The final global model is exported to `hybrid_model/`, which the dashboard loads.

### 2.2 Detection

```
network packets
      |
      v
flow features (30 CIC-IDS2017 features per connection)
      |
      +--> Autoencoder (trained on normal traffic only)  --> reconstruction error --> anomaly score
      +--> XGBoost (normal vs attack)                    --> calibrated probability --> attack score
                                                                   |
                                  final score = max(anomaly score, attack score)
                                  ATTACK if final score > 0.5

live traffic only: behavioural port-scan rule (one source touching >= 20 ports of one host within 10 s)
```

The two models complement each other. XGBoost recognises attack patterns it has seen before. The Autoencoder learns what normal traffic looks like and flags anything it cannot reconstruct, which gives a chance to catch new (zero-day) attacks. The rule is implemented in `core/decision.py`.

The dashboard shows three alert levels:

| Level | Raised by | Effect |
|---|---|---|
| Attack | XGBoost classifier or the port-scan rule | Named, counted, may lead to a block |
| Unusual | Autoencoder only | Shown for information, never blocked |
| Normal | neither | - |

---

## 3. Repository structure

```
.
|-- app.py                     Streamlit dashboard (main entry point)
|-- main.py                    Live IDS without a dashboard (prints one line per verdict)
|-- requirements.txt           Python dependencies
|
|-- core/                      Detection, protection and logging logic
|   |-- predictor.py           Loads the model once; scores and explains flows
|   |-- decision.py            Hybrid decision rule, threshold choice, Platt scaling
|   |-- prevention.py          Automatic blocking (practice mode by default, audit log, undo)
|   |-- scan_detector.py       Behavioural port-scan detector for live traffic
|   |-- simulator.py           "Try an Attack" profiles (one real recorded flow per attack type)
|   |-- state.py               Session statistics and alert levels
|   `-- persistence.py         SQLite event store (logs/ids_events.sqlite)
|
|-- network/                   Live packet capture
|   |-- sniffer.py             Scapy capture thread
|   |-- features.py            Packets -> 30 CIC-IDS2017 flow features
|   |-- baseline.py            Learns a live anomaly threshold for the local network
|   |-- live_check.py          Live validation (normal traffic, port scan of this machine)
|   `-- capture_local.py       Records this computer's normal traffic for local adaptation
|
|-- federated/                 Federated learning pipeline and experiments
|   |-- config.py              Nodes, label map, hyper-parameters
|   |-- prepare_data.py        8 CSV files -> 4 node partitions + held-out test set
|   |-- gen_certs.py           TLS certificates for server and nodes
|   |-- run_federated.py       Starts the server and the 4 nodes on this machine
|   |-- server.py, client.py   Flower server and node
|   |-- calibrate.py           Server-side threshold calibration
|   |-- evaluate.py            Phase 1 vs centralized vs federated comparison
|   |-- export_global_model.py Installs the global model into hybrid_model/
|   |-- make_prototypes.py     Builds the dashboard's test-traffic profiles
|   |-- local_adapt.py         Local adaptation node
|   |-- dp_analysis.py         Differential privacy budget
|   |-- comm_analysis.py       Communication cost
|   |-- lstm_experiment.py     Temporal (LSTM) model experiment
|   |-- cross_dataset.py       Test on CSE-CIC-IDS2018
|   |-- data/                  Small metadata files (large data files are generated, not stored)
|   `-- logs/                  JSON results behind every number in this README
|
|-- hybrid_model/              Trained model used by the dashboard (ready to use)
|-- tests/                     Automated tests (pytest)
`-- assets/                    Figures used in this README
```

---

## 4. Quick start: run the dashboard

The trained model is included, so the dashboard runs without downloading the dataset or training anything.

### 4.1 Requirements

- Python 3.11, 3.12 or 3.13 (64-bit)
- About 2 GB of free disk space for the Python packages
- Optional, for live traffic monitoring on Windows: [Npcap](https://npcap.com) (on Linux and macOS, libpcap is usually already installed)

### 4.2 Install

Windows (PowerShell):

```powershell
git clone https://github.com/vk26kumar/Adaptive-AI-Driven-Intrusion-Detection-Protection-System.git
cd Adaptive-AI-Driven-Intrusion-Detection-Protection-System

python -m venv $HOME\aidaps-venv
& $HOME\aidaps-venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS:

```bash
git clone https://github.com/vk26kumar/Adaptive-AI-Driven-Intrusion-Detection-Protection-System.git
cd Adaptive-AI-Driven-Intrusion-Detection-Protection-System

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows the virtual environment is created in your home folder on purpose: TensorFlow fails to install when the path is longer than 260 characters, which easily happens inside OneDrive or deep project folders. If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### 4.3 Run

```bash
streamlit run app.py
```

### 4.4 Access

Open **http://localhost:8501** in a web browser. Streamlit usually opens it automatically. To stop the dashboard, press `Ctrl+C` in the terminal.

To use a different port: `streamlit run app.py --server.port 8600`.

---

## 5. Using the dashboard

The top of the page has **Start monitoring**, **Stop** and **Clear** buttons and four numbers: connections checked, attacks found, attackers blocked and the model's accuracy on test data. Below them are four tabs.

| Tab | What you can do |
|---|---|
| Live Monitor | Press **Start monitoring** to watch this computer's traffic. A green, yellow or red banner shows the current state. The table lists recent connections; the Alerts panel lists detections with a "Why?" explanation. Needs Npcap on Windows. |
| Try an Attack | Choose a traffic type (normal, DDoS, DoS, port scan, password guessing, bot, website attack) and press **Send test traffic**. One real recorded connection from the dataset is passed through the model and the verdict and its reasons are shown. Nothing is sent over the network, so this works on any computer. |
| Protection | Turn automatic blocking on or off, and switch between practice mode (records what it would block) and the real firewall. Blocked addresses can be unblocked here. Real blocking needs the dashboard to run as Administrator (Windows) or root (Linux). Private and local addresses are never blocked. |
| How It Was Trained | Plain-language summary of federated training, the accuracy table and the detection rate per attack type. A collapsed "Technical details" section shows training curves and communication cost. |

The fastest way to see the system work is the **Try an Attack** tab.

---

## 6. Other ways to run it

### 6.1 Live IDS in the terminal (no dashboard)

```bash
python main.py
```

Prints one line per checked connection, for example:

```
14:02:11 normal 192.168.1.10:443 TCP score=0.012 ml=0.001 dl=0.012 15.2ms
```

Needs Npcap (Windows) or root privileges (Linux). Stop with `Ctrl+C`. Automatic blocking is off by default; enable it with the environment variables in [Configuration](#9-configuration).

### 6.2 Automated tests

```bash
python -m pytest tests -q
```

30 tests cover the decision rule, feature extraction units, the port-scan detector, prevention (allowlist, threshold, undo), differential privacy settings and LIME/SHAP explanations. One test replays 20,000 real dataset flows and is skipped unless the prepared data exists (see section 7).

`tests/manual_firewall_check.py` is a separate manual check of real Windows Firewall blocking. It needs an Administrator prompt and is not run by pytest.

---

## 7. Reproducing the research results

This section is only needed to retrain the model or regenerate the numbers. The dashboard does not need it.

### 7.1 Download the dataset

Download the eight **MachineLearningCVE** CSV files of [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) (about 880 MB) and place them in a folder named `MachineLearningCVE` **next to** the repository folder:

```
parent-folder/
|-- MachineLearningCVE/        the 8 CSV files
`-- Adaptive-AI-Driven-Intrusion-Detection-Protection-System/
```

Or set the environment variable `CICIDS2017_DIR` to the folder that contains the CSV files.

### 7.2 Run the pipeline

```bash
python -m federated.prepare_data            # 2,830,743 flows -> 4 node files + test set (about 1 minute)
python -m federated.gen_certs               # TLS certificates (once)
python -m federated.run_federated --tls     # federated training: Autoencoder 15 rounds, then XGBoost 40 rounds
python -m federated.evaluate                # trains the centralized baseline and writes the comparison table
python -m federated.make_prototypes         # profiles for the "Try an Attack" tab
python -m federated.export_global_model     # installs the new model into hybrid_model/
python -m federated.comm_analysis           # communication cost summary
python -m pytest tests -q                   # all 30 tests, including the 20,000-flow replay
```

`run_federated` starts one server and four node processes on this computer. They talk only over `127.0.0.1:8085` and only exchange model parameters. Useful options:

| Option | Effect |
|---|---|
| `--only ae` / `--only xgb` | Train only one of the two models |
| `--rounds N` | Change the number of rounds |
| `--dp --noise 0.3 --clip 1.0` | Add server-side differential privacy to the Autoencoder |
| `--out-dir DIR` | Save the global model somewhere other than `hybrid_model_fl/` |

### 7.3 Additional experiments

| Command | Experiment | Result file |
|---|---|---|
| `python -m federated.dp_analysis` | Differential privacy budget | `federated/logs/dp_analysis.json` |
| `python -m federated.lstm_experiment` | Temporal LSTM model | `federated/logs/lstm_experiment.json` |
| `python -m federated.cross_dataset` | Test on CSE-CIC-IDS2018 (needs that dataset in `CSE-CIC-IDS2018/` next to the repo, or `CICIDS2018_DIR`) | `federated/logs/cross_dataset_2018.json` |
| `python -m network.live_check --scenario benign` | Live capture of normal traffic | `logs/` |
| `python -m network.live_check --scenario portscan` | Port scan of this machine over loopback | `logs/` |
| `python -m network.baseline --minutes 5` | Learn the live anomaly threshold for this network | `logs/live_baseline.json` |
| See below | Local adaptation node | `federated/logs/local_adaptation.json` |

Local adaptation (record this computer's normal traffic twice, train on the first capture, test on the second):

```bash
python -m network.capture_local --minutes 10 --out federated/data/local_train.npz
python -m network.capture_local --minutes 5  --out federated/data/local_test.npz
python -m federated.local_adapt --train federated/data/local_train.npz --test federated/data/local_test.npz
```

---

## 8. Results

All numbers come from the JSON files in `federated/logs/`. The test set is the report half of the server's held-out data: 283,074 flows, of which 55,741 are attacks. Nothing tuned on the calibration half is measured on the report half.

### 8.1 Overall

| Model | Accuracy | Precision | Recall | F1 | False positive rate | Raw rows sent to server |
|---|---|---|---|---|---|---|
| Phase 1 hybrid (trained on DDoS day only) | 88.92% | 86.62% | 51.75% | 64.79% | 1.96% | 225,745 |
| Centralized hybrid (all data in one place) | 99.31% | 96.61% | 100.00% | 98.27% | 0.86% | 2,264,594 |
| **Federated hybrid (this work)** | **99.28%** | 96.53% | **99.94%** | 98.20% | 0.88% | **0** |
| Federated + local adaptation node (deployed) | 99.26% | 96.44% | 99.92% | 98.15% | 0.90% | 0 |

Federated training matches centralized training within 0.03 percentage points of accuracy while no raw data leaves any node.

### 8.2 Detection rate per attack type

![Detection rate per attack type](assets/detection_by_attack_type.png)

| Attack type | Phase 1 | Centralized | Federated |
|---|---|---|---|
| DDoS | 100.0% | 100.0% | 99.9% |
| DoS | 60.5% | 100.0% | 99.9% |
| PortScan | 5.3% | 100.0% | 100.0% |
| BruteForce | 0.1% | 100.0% | 100.0% |
| Bot | 5.9% | 99.5% | 97.0% |
| WebAttack | 3.7% | 100.0% | 98.6% |

### 8.3 Communication cost

| Model | Rounds | Total traffic (4 nodes, TLS) |
|---|---|---|
| Autoencoder (FedAvg) | 15 | 14 MB (117 KB per node per round) |
| XGBoost (tree bagging) | 40 | 256 MB (the shared model grows to 3.1 MB and is sent to every node each round) |
| Centralized alternative | - | 274 MB of raw traffic uploaded |

Sending only the new trees each round instead of the whole model would cut the XGBoost traffic by about 20 times.

### 8.4 Local adaptation

The deployment computer joined as a fifth node: 351 snapshots of its own normal traffic plus 134,423 public training flows, 30 extra trees, then server recalibration. On a separate later capture of 4,403 snapshots, normal traffic wrongly called an attack by the classifier fell from **0.61% to 0.00%**, while test accuracy changed only from 99.28% to 99.26%.

### 8.5 Differential privacy (measured; not useful with 4 nodes)

| Setting | Epsilon (delta = 1e-5) | Autoencoder error on normal traffic | Usable |
|---|---|---|---|
| No DP | infinite | 2.8e-05 | reference |
| noise 0.3, clip 1.0, 15 rounds | 145 | 1.5e-01 | no, the model does not train |
| noise 0.05, clip 20, 15 rounds | 3,372 | 1.9e-01 | no |
| noise 0.01, clip 1.0, 40 rounds | 203,151 | 3.3e-05 | accurate, but no real privacy |

With only four clients, noise strong enough for a meaningful privacy budget destroys the model. Client-level DP needs hundreds of clients. Privacy in this system therefore rests on the architecture (raw traffic never leaves a node) and on TLS.

### 8.6 Temporal model (negative result)

An LSTM over windows of 10 consecutive flows reached 88.5% accuracy and 63.2% recall, against 96.5% and 99.9% for the flow-level hybrid on the same chronological split. It is kept as a documented experiment and not used in the deployed system.

### 8.7 Live validation (Windows 11, Npcap 1.90)

The live capture path was tested on real traffic. Seven defects found in the first live runs were fixed and covered by unit tests (packet timestamps, per-flow inference throttling, active timeout, flow direction, early classification, alert source, multicast scope).

| Live run on normal traffic | Packets classified | Flagged |
|---|---|---|
| Before the fixes | 1,875 | 74.7% |
| After the fixes | 1,301 | 11.8% |
| After the fixes, with a learned local baseline | 1,284 | **0.9%** |

A port scan of the machine was not detected by the per-flow model because CIC-IDS2017 port scans carry tool-specific TCP values that a Windows scan does not have. The behavioural port-scan rule (`core/scan_detector.py`) detects it and names the scanning source. Real firewall blocking and undo were verified as Administrator (`federated/logs/firewall_check.json`).

### 8.8 Cross-dataset test (negative result)

The deployed model, unchanged, was tested on CSE-CIC-IDS2018 (16.2 million flows, recorded a year later on a different network). It detected only **4.2%** of attacks (population-weighted; false positive rate 2.1%). Together with the live port-scan finding, this shows that the supervised model learned the tools and machines of the 2017 testbed rather than attack behaviour in general. Adding 2018 data as further federated nodes is the natural next step; the column mapping already exists in `federated/prepare_data.py`.

---

## 9. Configuration

All settings are optional environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `IDS_IFACE` | system default | Network adapter to capture from (for example `\Device\NPF_Loopback`) |
| `IDS_LIVE_THRESHOLD` | `0.5` | Score above which a live flow is an attack |
| `IDS_INCLUDE_MULTICAST` | `0` | `1` also judges multicast and broadcast traffic |
| `IDS_AUTOBLOCK` | `0` | `1` enables automatic blocking in `main.py` |
| `IDS_APPLY_FIREWALL` | `0` | `1` makes `main.py` write real firewall rules (otherwise practice mode) |
| `IDS_BLOCK_THRESHOLD` | `0.75` | Minimum score of an alert that counts towards a block |
| `IDS_BLOCK_MIN_HITS` | `3` | Strong alerts needed before blocking |
| `IDS_BLOCK_WINDOW_S` | `60` | Time window for those alerts, in seconds |
| `IDS_SCAN_MIN_PORTS` | `20` | Distinct ports that count as a port scan |
| `IDS_SCAN_WINDOW_S` | `10` | Time window of the port-scan rule, in seconds |
| `IDS_MODEL_DIR` | `hybrid_model/` | Folder of the model to load |
| `IDS_DB_PATH` | `logs/ids_events.sqlite` | Event database |
| `CICIDS2017_DIR` | `../MachineLearningCVE` | CIC-IDS2017 CSV folder (training only) |
| `CICIDS2018_DIR` | `../CSE-CIC-IDS2018` | CSE-CIC-IDS2018 CSV folder (cross-dataset test only) |

Example (PowerShell): `$env:IDS_AUTOBLOCK = "1"; python main.py`. Example (bash): `IDS_AUTOBLOCK=1 python main.py`.

---

## 10. Limitations

- The supervised model generalises poorly to other networks (4.2% recall on CSE-CIC-IDS2018).
- Attacks other than port scans were not tested live, because no isolated lab network was available.
- Federated training was run with the four nodes as separate processes on one computer over TLS, not on physically separate machines.
- Differential privacy is implemented and measured but does not give useful privacy with only four nodes.

---

## 11. Troubleshooting

| Problem | Solution |
|---|---|
| `pip install` fails on TensorFlow with a long path error (Windows) | Create the virtual environment in a short path such as `C:\Users\<you>\aidaps-venv`, as in section 4.2, or enable Windows long paths. |
| "Live capture is not available" in the dashboard | Install [Npcap](https://npcap.com). Leave "Restrict Npcap driver's access to Administrators only" unchecked so no admin rights are needed. The Try an Attack tab works without it. |
| Live Monitor shows no connections | Generate some traffic (open a web page). If the computer has several adapters, set `IDS_IFACE`. |
| Real blocking reports "requires elevation" | Start the terminal as Administrator (Windows) or use `sudo` (Linux) before running the dashboard. |
| Port 8501 is already in use | `streamlit run app.py --server.port 8600` |
| `federated.prepare_data` finds no CSV files | Check the folder layout in section 7.1 or set `CICIDS2017_DIR`. |

---

## 12. Dataset, references and license

### Dataset

**CIC-IDS2017**, Canadian Institute for Cybersecurity, University of New Brunswick: all eight MachineLearningCVE files, 2,830,743 flows (normal 2,273,097; DoS 252,661; PortScan 158,930; DDoS 128,027; BruteForce 13,835; WebAttack 2,180; Bot 1,966; Infiltration and Heartbleed 47). 30 features were selected by Random Forest importance. Source: <https://www.unb.ca/cic/datasets/ids-2017.html>

**CSE-CIC-IDS2018** was used only for the cross-dataset test, never for training: the 10 "Processed Traffic Data for ML Algorithms" CSV files (16,232,943 flows) from the public bucket `s3://cse-cic-ids2018/`.

The datasets are not included in this repository.

### References

1. H. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. A. y Arcas. Communication-efficient learning of deep networks from decentralized data. AISTATS (PMLR), 2017.
2. D. J. Beutel et al. Flower: A friendly federated learning framework. arXiv:2007.14390, 2020.
3. A. L. Buczak, E. Guven. A survey of data mining and machine learning methods for cyber security intrusion detection. IEEE Communications Surveys and Tutorials, 2016.
4. P. Garcia-Teodoro, J. Diaz-Verdejo, G. Macia-Fernandez, E. Vazquez. Anomaly-based network intrusion detection: Techniques, systems and challenges. Computers and Security, 2009.
5. S. M. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. NeurIPS, 2017.
6. I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. Toward generating a new intrusion detection dataset and intrusion traffic characterization. ICISSP, 2018.

### License

Released under the MIT License. See [LICENSE](LICENSE).
