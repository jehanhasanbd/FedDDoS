```angular2html
dos_classification_research/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   ├── __init__.py
│   ├── config.yaml
│   └── logging_config.yaml
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocessing.py
│   │   ├── synthetic_generation.py
│   │   └── data_loader.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_model.py
│   │   ├── hierarchical_model.py
│   │   ├── binary_classifier.py
│   │   └── multiclass_classifier.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── hyperparameter_tuning.py
│   │   └── cross_validation.py
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       ├── visualization.py
│       └── report_generator.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_evaluation.ipynb
├── tests/
│   ├── __init__.py
│   ├── test_data_preprocessing.py
│   ├── test_models.py
│   └── test_evaluation.py
├── scripts/
│   ├── run_pipeline.py
│   └── generate_reports.py
├── data/
│   ├── raw/
│   ├── processed/
│   ├── synthetic/
│   └── results/
└── logs/
```

# DoS Attack Classification Research

A comprehensive research framework for 12-class Denial of Service (DoS) attack classification using hierarchical machine learning approaches.

## 📊 Overview

This project implements a hierarchical classification system for detecting and classifying 12 types of DoS attacks:
- ACK fragmentation
- DDoS-ICMP fragmentation
- DDoS PSHACK flood
- DDoS RSTFIN flood
- HTTP flood
- ICMP flood
- SlowLoris
- SYN flood
- SynonymousIP flood
- TCP flood
- UDP flood
- UDP fragmentation

## 🏗️ Architecture

### Hierarchical Classification Approach

```angular2html

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/your-repo/dos-classification-research.git
cd dos-classification-research

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

```angular2html
# Run complete pipeline
python scripts/run_pipeline.py

# Or run individual steps
python scripts/run_pipeline.py --step preprocess
python scripts/run_pipeline.py --step train
python scripts/run_pipeline.py --step evaluate
```