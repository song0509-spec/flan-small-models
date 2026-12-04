| Model | GSM8K (in-task) | BoolQ | RTE | ARC-Easy | ARC-Challenge | OpenBookQA | HellaSwag | WinoGrande | Unseen avg |
|---|---|---|---|---|---|---|---|---|---|
| Base (no tuning) | 74% | 78.0% | 79.8% | 92.3% | 76.7% | 72.0% | 67.3% | 53.0% | 74.2% |
| SFT on GSM8K, with instruction | 46% | 77.7% | 79.4% | 91.3% | 76.3% | 72.3% | 68.3% | 51.3% | 73.8% |
| SFT on GSM8K, no instruction | 42% | 79.3% | 78.7% | 90.7% | 76.0% | 74.7% | 66.7% | 51.7% | 74.0% |

Change vs base, SFT on GSM8K, with instruction: BoolQ -0.3, RTE -0.4, ARC-Easy -1.0, ARC-Challenge -0.3, OpenBookQA +0.3, HellaSwag +1.0, WinoGrande -1.7 | avg -0.3 pts
Change vs base, SFT on GSM8K, no instruction: BoolQ +1.3, RTE -1.1, ARC-Easy -1.7, ARC-Challenge -0.7, OpenBookQA +2.7, HellaSwag -0.7, WinoGrande -1.3 | avg -0.2 pts
