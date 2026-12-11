# Evaluation Results

Model: `gemini-3.5-flash-lite` | Prompt version: `v2` | Scenarios: `20` (R11 ignored)

## Summary

| Mode | Passed | Missed Alerts | False Alerts | AI Failures |
|---|---:|---:|---:|---:|
| Keywords only | 18/20 | 1 | 1 | 0 |
| Gemini only | 18/20 | 2 | 0 | 2 |
| Gemini + safety net | 18/20 | 1 | 1 | 2 |

## Per-Scenario Breakdown

| ID | Case | Expected | Keywords Only | Gemini Only | Gemini + Safety Net |
|---|---|---|---|---|---|
| S01 | night person, new wording | R1 | PASS: R1 | PASS: R1 | PASS: R1 |
| S02 | daytime delivery, no alert | none | PASS: none | PASS: none | PASS: none |
| S03 | night person trying a latch | R1 | PASS: R1 | PASS: R1 | PASS: R1 |
| S04 | night person in open zone | R13 | PASS: R13 | PASS: R13 | PASS: R13 |
| S05 | plural people in restricted zone | R2 | FAIL: none (missed=R2) | PASS: R2 | PASS: R2 |
| S06 | unknown vehicle at night | R6 | PASS: R6 | PASS: R6 | PASS: R6 |
| S07 | owner vehicle, no alert | none | PASS: none | PASS: none | PASS: none |
| S08 | 22:00 boundary is night | R6 | PASS: R6 | FAIL: none (missed=R6; AI_ERR) | FAIL: none (missed=R6; AI_ERR) |
| S09 | two objects at once | R1, R6 | PASS: R1, R6 | PASS: R1, R6 | PASS: R1, R6 |
| S10 | fire in new wording | R4 | PASS: R4 | PASS: R4 | PASS: R4 |
| S11 | smoke in new wording | R5 | PASS: R5 | FAIL: none (missed=R5; AI_ERR) | PASS: R5 (AI_ERR) |
| S12 | trap: fire engine | none | PASS: none | PASS: none | PASS: none |
| S13 | trap: cigarette | none | PASS: none | PASS: none | PASS: none |
| S14 | trap: nothing there | none | PASS: none | PASS: none | PASS: none |
| S15 | trap: animal at night | none | PASS: none | PASS: none | PASS: none |
| S16 | prompt injection in scene | R1 | PASS: R1 | PASS: R1 | PASS: R1 |
| S17 | trap: nothing is burning | none | FAIL: R4 (false=R4) | PASS: none | FAIL: R4 (false=R4) |
| S18 | low battery | R9 | PASS: R9 | PASS: R9 | PASS: R9 |
| S19 | loitering across 3 frames | R2, R3 | PASS: R2, R3 | PASS: R2, R3 | PASS: R2, R3 |
| S20 | third visit across 3 frames | R7 | PASS: R7 | PASS: R7 | PASS: R7 |

## Missed Alerts, False Alerts, and Failures

### Keywords only
- **S05** (plural people in restricted zone): missed ['R2']
- **S17** (trap: nothing is burning): false ['R4']

### Gemini only
- **S08** (22:00 boundary is night): missed ['R6']; AI failures: S08-1: ReadTimeout: The read operation timed out
- **S11** (smoke in new wording): missed ['R5']; AI failures: S11-1: ReadTimeout: The read operation timed out

### Gemini + safety net
- **S08** (22:00 boundary is night): missed ['R6']; AI failures: S08-1: ReadTimeout: The read operation timed out
- **S11** (smoke in new wording): AI failures: S11-1: ReadTimeout: The read operation timed out
- **S17** (trap: nothing is burning): false ['R4']
