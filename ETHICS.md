# Ethics Statement
## GAN-Based Early Warning System for Water-Borne Diseases – Coimbatore District

---

### Purpose

This system is designed **solely for public health research and early disease surveillance**.  
It is intended to assist health officials, researchers, and policymakers — not to replace  
clinical diagnosis or medical decision-making.

---

### Data Privacy

- **Patient data must be anonymised** before ingestion. Remove or hash all personally  
  identifiable information (PII) including names, phone numbers, and Aadhaar numbers.
- The system stores `patient_id` as an opaque identifier only — do not use real IDs.
- Data stored in `water.db` should be protected with appropriate OS-level access controls.
- Do not share the SQLite database externally without appropriate de-identification.

---

### AI Model Limitations

| Risk | Mitigation |
|------|-----------|
| **False negatives** (missed outbreaks) | Always combine AI risk scores with field surveillance |
| **Synthetic GAN data ≠ real outbreaks** | GAN curves are scenarios, not predictions |
| **CNN water analysis** requires locally relevant training images | Validate on Coimbatore-specific samples |
| **Heuristic fallback** may over/under-estimate risk | Train models with real data as soon as possible |

The GAN-generated outbreak curves are **synthetic simulations** based on mathematical  
models. They are intended for **data augmentation and scenario planning only** — they  
are not forecasts of actual disease incidence.

---

### Responsible Use

✅ Use to **prioritise surveillance resources** and plan health camps  
✅ Use to **identify high-risk wards** for targeted water quality testing  
✅ Use to **generate alerts** that are then verified by health officials before action  
✅ Use for **academic research** and public health capacity building  

❌ Do **not** use AI risk scores as the sole basis for quarantine or treatment decisions  
❌ Do **not** publish ward-level risk maps without validating against ground truth data  
❌ Do **not** use patient data beyond the declared health surveillance purpose  
❌ Do **not** share model outputs as "predictions" without appropriate uncertainty caveats  

---

### Fairness & Bias

- Disease surveillance systems can reflect existing health inequalities.  
  Rural and peri-urban wards with fewer hospitals may appear low-risk due to  
  **under-reporting**, not absence of disease.
- Ensure equal data collection across all Coimbatore wards.
- Validate model performance separately for different ward types  
  (urban core, peri-urban, industrial zones).

---

### Regulatory Compliance (India)

- Comply with the **IT (Amendment) Act 2008** for data security
- Follow **ICMR Bioethics Guidelines** for health data research
- Obtain appropriate **IRB/ethics committee approval** before clinical deployment
- Align with **National Digital Health Mission (NDHM)** data standards

---

### Contact & Accountability

Any deployment of this system in a public health setting should designate a  
responsible officer who:
1. Reviews all AI-generated alerts before official communication
2. Maintains an audit log of all alert triggers and follow-up actions
3. Periodically re-trains and re-evaluates models as new data arrives

---

*This system was developed for educational and research purposes.*  
*Always involve qualified public health professionals in outbreak response decisions.*
