# MoE expert granularity vs. network on GH200

## Contents

- [0. Summary](#0-summary)
- [1. Research question and prediction](#1-research-question-and-prediction)
  - [1.1 Expert granularity](#11-expert-granularity)
  - [1.2 Communication cost model](#12-communication-cost-model)
  - [1.3 Network measured](#13-network-measured)
- [2. Setup](#2-setup)
  - [2.1 Cluster and software](#21-cluster-and-software)
  - [2.2 Training metric](#22-training-metric)
  - [2.3 Serving metric](#23-serving-metric)
  - [2.4 Reproducing](#24-reproducing)
- [3. Training](#3-training)
  - [3.1 Unoptimised baseline](#31-unoptimised-baseline)
  - [3.2 Grouped GEMM as the real base](#32-grouped-gemm-as-the-real-base)
  - [3.3 Levers one at a time](#33-levers-one-at-a-time)
  - [3.4 Levers combined on 2, 4 and 8 nodes](#34-levers-combined-on-2-4-and-8-nodes)
  - [3.5 Two-stage token exchange](#35-two-stage-token-exchange)
  - [3.6 Large models](#36-large-models)
  - [3.7 Granularity vs network: measured against predicted](#37-granularity-vs-network-measured-against-predicted)
- [4. Serving](#4-serving)
  - [4.1 Models and baseline](#41-models-and-baseline)
  - [4.2 Levers one at a time](#42-levers-one-at-a-time)
  - [4.3 Best configuration per model](#43-best-configuration-per-model)
  - [4.4 Where the experts live: TP vs EP vs DP attention](#44-where-the-experts-live-tp-vs-ep-vs-dp-attention)
  - [4.5 Load imbalance under EP](#45-load-imbalance-under-ep)
  - [4.6 Granularity sweep on 1, 2 and 4 nodes](#46-granularity-sweep-on-1-2-and-4-nodes)
  - [4.7 Workloads](#47-workloads)
- [5. Answer to the research question](#5-answer-to-the-research-question)
  - [5.1 Training vs serving](#51-training-vs-serving)
  - [5.2 What the model got right and what it missed](#52-what-the-model-got-right-and-what-it-missed)
- [6. Limitations](#6-limitations)
- [7. Contributions](#7-contributions)
- [Appendix](#appendix)
  - [A. Full result tables and job IDs](#a-full-result-tables-and-job-ids)
  - [B. Detailed write-ups](#b-detailed-write-ups)

## 0. Summary

## 1. Research question and prediction

### 1.1 Expert granularity

### 1.2 Communication cost model

### 1.3 Network measured

## 2. Setup

### 2.1 Cluster and software

### 2.2 Training metric

### 2.3 Serving metric

### 2.4 Reproducing

## 3. Training

### 3.1 Unoptimised baseline

### 3.2 Grouped GEMM as the real base

### 3.3 Levers one at a time

### 3.4 Levers combined on 2, 4 and 8 nodes

### 3.5 Two-stage token exchange

### 3.6 Large models

### 3.7 Granularity vs network: measured against predicted

## 4. Serving

### 4.1 Models and baseline

### 4.2 Levers one at a time

### 4.3 Best configuration per model

### 4.4 Where the experts live: TP vs EP vs DP attention

### 4.5 Load imbalance under EP

### 4.6 Granularity sweep on 1, 2 and 4 nodes

### 4.7 Workloads

## 5. Answer to the research question

### 5.1 Training vs serving

### 5.2 What the model got right and what it missed

## 6. Limitations

## 7. Contributions

## Appendix

### A. Full result tables and job IDs

### B. Detailed write-ups
