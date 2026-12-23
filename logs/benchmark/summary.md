# Matcher benchmark

43 commands. Correct = returned exactly the objects that fit.

| Matcher | All | direct | synonym | colour-mixup | asr-error | ambiguous | spatial | relation | indirect | not-found | Asks instead | Missed | **Wrong** | Median latency | Fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rule | **91%** | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 20% | 100% | 4 | 0 | **0** | 0 ms | 0 |
| hybrid:ollama:qwen2.5:3b | **98%** | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 80% | 100% | 1 | 0 | **0** | 0 ms | 0 |

Asks instead: the right object was among several candidates, so the system would ask (safe).
Missed: 'I can't find that' although the object is there (safe, the operator repeats).
Wrong: the system would pick or offer only objects the operator did not mean (unsafe).
Fallbacks: LLM replies that failed (bad JSON or timeout) and were answered by the rule matcher.
