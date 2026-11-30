# MedCalc-Bench Verified

Converted by `python -m slm_decomposition.medcalc` from MedCalc-Bench Verified v1.0.7 (huggingface.co/datasets/nsk7153/MedCalc-Bench-Verified, revision 58fc3de5; github.com/nikhilk7153/MedCalc-Bench-Verified), a corrected version of MedCalc-Bench (Khandekar et al., NeurIPS 2024). **Licence: CC-BY-SA 4.0** (attribution, share-alike), which also covers these derived files. Patient notes come from published PubMed Central case reports.

- `test`: the official 1,100 items (20 per calculator, 55 calculators), unchanged.
- `dev`: 548 items (10 per calculator; 8 for FeverPAIN) from the training file, using notes that are not in the test file.
- `train.json.gz`: 7,750 items whose note (by ID or text) is in neither test nor dev. 628 training items share a note with test and 1,612 with dev, and are left out.
- References keep the gold parameters (`entities`), the answer, the accepted range (`lower`, `upper`) and the explanation.
