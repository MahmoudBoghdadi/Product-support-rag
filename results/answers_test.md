572 held-back questions, same language model for all three (Gemma 4 E2B, 4-bit).
Intervals are 95%, resampled by spec, because questions about the same spec fail together.

| | Questions | plain | careful | ours |
|---|---|---|---|---|
| one clear answer | 212 | 87.3% (83 to 91) | 86.3% (82 to 91) | 85.8% (80 to 92) |
| contradicting answers | 112 | 27.7% (15 to 41) | 56.2% (39 to 72) | 86.6% (76 to 96) |
| no answer in the listing | 208 | 60.1% (51 to 69) | 72.6% (64 to 81) | 82.2% (75 to 89) |
| off topic | 40 | 77.5% (62 to 90) | 90.0% (80 to 98) | 95.0% (88 to 100) |
| median seconds, 4 at a time on 4 cores | | 7.6 | 7.7 | 10.4 |

ours minus careful: contradictions +30 points (14 to 48), no answer +10 (2 to 18), one clear answer -0.5 (-8 to +7)
