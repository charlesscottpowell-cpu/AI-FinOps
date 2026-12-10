[benchmark.md](https://github.com/user-attachments/files/36186533/benchmark.md)
| Model | 1st-pass | AI success | Human % | Retries/task | p50 ms | Tokens in/out | $/successful task | $/completed task | Pareto |
|---|---|---|---|---|---|---|---|---|---|
| frontier-xl | 87.3% | 99.3% | 0.7% | 0.13 | 2,379 | 484/268 | $0.0310 | $0.0475 | yes |
| frontier-l | 84.3% | 96.7% | 3.3% | 0.16 | 1,399 | 488/275 | $0.0067 | $0.0898 |  |
| open-70b | 67.3% | 87.3% | 12.7% | 0.33 | 929 | 480/241 | $0.0007 | $0.3173 |  |
| efficient-s | 60.7% | 78.3% | 21.7% | 0.39 | 455 | 487/246 | $0.0008 | $0.5423 |  |

AI success by task category:

| Model | classification | code | extraction | reasoning | summarization |
|---|---|---|---|---|---|
| frontier-xl | 100% | 100% | 100% | 97% | 100% |
| frontier-l | 100% | 92% | 98% | 93% | 100% |
| efficient-s | 100% | 63% | 97% | 35% | 97% |
| open-70b | 98% | 87% | 98% | 62% | 92% |
