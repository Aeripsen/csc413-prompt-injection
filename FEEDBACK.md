# Proposal feedback (Crowdmark, graded 37/40)

Copied from Crowdmark on Dec 1. Fix every item in the final report. Owner in brackets.

## Where we lost marks
- Work Division 3/4: add rough weekly time or milestones per person. (Sepehr)
- Writing Mechanics 3.5/4: typos and inconsistent names, list below. (everyone, own sections)
- Audience Expectations 2.5/4: names and jargon not explained, list below. (everyone, own sections)

## Fix list
- [ ] Spell out SPML on first use (abstract, 3.1, 4). Define every dataset and method name on first use. (Anthony)
- [ ] Typo "SMPL" should be "SPML". (Vijay)
- [ ] Text says "four datasets" but Table 1 lists five (Deepset, SafeGuard, S-Labs, NeurAlchemy, SPML). Make them match. (Anthony)
- [ ] Pick one name: "user-only" vs "payload-only". Also "dual stream" vs "dual-stream". (everyone)
- [ ] Rewrite the Section 2.2 sentence "if user inputs are only classified independently, the system instructions they may be trying to override are added into context". It reads as the opposite of what we mean. (Anthony)
- [ ] Write "instructions or data", not "instructions/data". (Anthony)
- [ ] Say what DeBERTa is (Decoding-enhanced BERT with disentangled attention) and how it differs from a standard Transformer encoder. (Vijay)
- [ ] Explain "disentangled multi-head self-attention" in a sentence. (Vijay)
- [ ] Spell out GELU (Gaussian Error Linear Unit). (Vijay)
- [ ] Notation: text has y-hat in R^2 (two class probabilities), Figure 1 has y-hat = P(Injection | X) in [0, 1]. Make them the same. (Vijay)
- [ ] Explain "zero-day" for a CSC413 reader. (Sepehr)
- [ ] Sections 3.3 and 4.3 both describe the cross-dataset train/eval protocol. Put it in one place. (Anthony + Vijay)

## TA's overall note
Scope is manageable. Focus first on a working end-to-end core experiment, then use the item feedback to refine.
