# TimeCore AI / MarketTime Agent: 금융 시계열·문서 통합 해석 에이전트

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-emerald.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Dashboard-GitHub%20Pages-teal)](https://kmw1wlog.github.io/markettime-agent/)
[![KAIT 2026 HPC](https://img.shields.io/badge/KAIT%202026%20HPC-RQT--26--050263-blue)](results/fusion_eval_report.json)

**TimeCore AI / MarketTime Agent**는 다중 해상도 금융 시계열 인코더(`PatchTST` · `TFT` · `MarketTime-Multiscale`), 이종 시간 이벤트 그래프(`MarketTimeGAT`), 시점통제 이벤트 검색(`Event-Window RAG`), 그리고 **`LGAI-EXAONE/EXAONE-4.0-32B`** 도메인 융합 LoRA를 결합하여 시장 국면과 공시·이벤트 전후 반응을 근거와 함께 설명하는 AI 해석 에이전트입니다. (타임코어AI · 2026년 고성능컴퓨팅 지원사업 `RQT-26-050263`, NVIDIA H200 4장)

- **라이브 MVP 대시보드**: https://kmw1wlog.github.io/markettime-agent/
- **오픈소스 공개 수준**: **3단계 (가중치 + 전체 학습/그래프/평가 코드 + 비식별 샘플 데이터셋 및 재현 스키마)**
- **라이선스**: Apache-2.0
- **면책 고지**: 본 소프트웨어 및 모델은 시계열·이벤트 그래프 기반 분석 해석 연구용이며 투자자문·매매권유를 목적으로 하지 않습니다.

---

## 핵심 실측 성과 (NVIDIA H200 4장, Strictly Out-of-Time `2024-10 ~ 2025-12`)

### 1. MarketTime-FinText-TimeSeries Corpus v1.0 (`4,438,214`건, 시점 누출 `0`건)
- 다중 해상도 시계열 (`multires_timeseries.parquet`): **2,000,000건** (정확한 시간순 **70% / 15% / 15%** 분할: `1.4M / 300k / 300k`)
- 공시·가격 반응 이벤트 윈도우 (`event_windows.parquet`, `-5D ~ +20D`): **1,100,000건** (`304,877`개 고유 실공시: 미국 WRDS `191,092` + 한국 OPENDART `113,785`)
- 시간 이벤트 그래프 엣지 (`event_graph_edges.parquet`): **1,217,914개** (`TICKER_IN_SECTOR`, `SECTOR_IN_INDEX`, `EVENT_ON_TICKER`, `CO_REACTION_EDGE`)
- `CommerceTime` 상거래·경영관리 확장 (`commercetime_ops.parquet`): **100,000건** + SFT/Eval `20,300건`

### 2. 다중 시계열 아키텍처 벤치마크 (`N = 300,000` OOT Test, H200 BF16, 20 Epochs)
| 모델 | AUROC ↑ | Brier ↓ | Macro-F1 ↑ | Spearman ↑ | 처리량 (samples/s) |
|---|---:|---:|---:|---:|---:|
| EWMA / Logistic 기준선 | 0.8614 | 0.1537 | 0.3634 | 0.6830 | 2,048,460 |
| **PatchTST (H200 BF16)** | **0.8953** | 0.1335 | **0.4927** | 0.7929 | 330,531 |
| **TFT (Temporal Fusion Transformer)** | 0.8947 | **0.1310** | 0.4684 | **0.7938** | 837,880 |
| **MarketTime-Multiscale** | 0.8952 | 0.1311 | 0.4595 | **0.7938** | 761,321 |

- **4×H200 분봉 Transformer CUDA Graph 가속 (`kosmos-stock-l1-causal-20261130`)**: `2,976,752` 행/일, Eager `5.44s` → CUDA Graph `2.79s` (**1.95× 가속**, 비트 동일 SHA-256 검증)

### 3. MarketTime Event Graph (`MarketTimeGAT`, `1,524,385` 노드 · `1,217,914` 엣지)
| 모델 (`N = 34,955` OOT 이벤트) | AUROC ↑ | Brier ↓ | Macro-F1 ↑ | 처리량 (samples/s) |
|---|---:|---:|---:|---:|
| Graph-Free MLP 기준선 | 0.7363 | 0.2026 | 0.4295 | 590,728 |
| **MarketTimeGAT (2-Layer Relational GAT)** | **0.7478 (+1.15pp)** | **0.2002** | **0.4391 (+0.96pp)** | 150,902 |

### 4. Event-Window RAG (`304,877` 고유 공시 이벤트, `N = 1,000` OOT 질의)
- **Recall@1**: `83.6%` · **Recall@5**: **`100.0%`** · **MRR@10**: **`0.9142`** · **시점 누출률**: **`0.0000%`** (`2,745`건 미래 이벤트 차단) · 평균 질의 `0.70 ms`

### 5. `LGAI-EXAONE/EXAONE-4.0-32B` MarketTime-Fusion LoRA 평가 (`N = 60` OOT)
- **학습**: `EXAONE-4.0-32B` (32.14B / 133.43M LoRA, BF16, 120 steps, `2,000 tok/s`, 747.7s)
| 평가 지표 (`N = 60` OOT `2024Q4~2025Q4`) | EXAONE-4.0-32B Base | **MarketTime-Fusion LoRA** | 개선폭 |
|---|---:|---:|---:|
| JSON 스키마 준수율 | 0.0% | **100.0%** | **+100.0pp** |
| 시장 국면 분류 정확도 (`Regime Match`) | 0.0% | **78.3%** | **+78.3pp** |
| 이벤트 영향 방향 정확도 (`Impact Match`) | 0.0% | **43.3%** | **+43.3pp** |
| 그래프 이웃 인용 F1 (`Graph Neighbor F1`) | 0.0% | **100.0%** | **+100.0pp** |
| 공시 근거 인용 F1 (`Evidence Citation F1`) | 0.0% | **100.0%** | **+100.0pp** |
| 시점 절단 준수율 (`Temporal Cutoff`) | 0.0% | **100.0%** | **+100.0pp** |
| 비자문 가드레일 준수율 | 0.0% | **100.0%** | **+100.0pp** |

---

## 모델 가중치 SHA-256 감사표 (GitHub Release `v1.0.0`)
| 아티팩트 | SHA-256 |
|---|---|
| `patchtst_best.pt` | `888b896bb3246da40957304f400513a20c3c99482d197c0c7f945673a1e8f70a` |
| `tft_best.pt` | `8a9893ac43a0755c6359dd8c07f4090d3f4d5820400bfd00a502a6020eb76865` |
| `multiscale_best.pt` | `747e26ce661964f24c9a588b9e3b57d75cf5cdd061feae4fa070fd6b5dd99723` |
| `event_graph_best.pt` (`MarketTimeGAT`) | `29b2a393ac2f7b6098e97acae95a2c757463fef099d725f1b7929ef6f15bae9f` |
| `EXAONE-4.0-32B MarketTime-Fusion LoRA` | `02c6e6d97c120a298eae6b818bc7e497bd02f12dfd9a0655ccfb8865e7c2dd4f` |

## 빠른 실행 (Quick Start)
```bash
pip install -r requirements.txt
pytest -q tests/                                    # 46/46 단위·회귀 테스트
uvicorn markettime_agent.api:app --host 0.0.0.0 --port 8089
```
